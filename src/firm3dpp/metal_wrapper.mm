// Metal host code for the CATAPULT kernels on Apple GPUs.
//
// Implements the same entry points as the CUDA host code in cuda_kernel.cu
// (boozer_gpu_tracing, boozer_saw_gpu_tracing, boozer_saw_nok_gpu_tracing,
// cartesian_gpu_tracing, test_gpu_interpolation and the test_derivatives_*
// family) for float only: Apple GPUs have no FP64, so the double
// specializations throw.
// The kernels are compiled at runtime from the embedded MSL source, which
// needs no Xcode Metal toolchain on the build machine. Buffers use the
// shared storage mode, so on Apple Silicon host and GPU read the same
// memory and there are no explicit transfers.
//
// The trace kernel is dispatched in chunks of max_steps DP5 steps, sized to
// a fixed GPU time (macOS kills a command buffer that runs too long while the
// display is on), with all per-particle state in device buffers; the host
// redispatches until every particle has reached its tmax or left the plasma.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <strings.h>
#include <unistd.h>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;
using std::vector;

#include "collisions.h"
#include "metal_kernel_embedded.h"

namespace {

constexpr int THREADS_PER_BLOCK = 32;
constexpr int PARTICLES_PER_BLOCK = 8;
constexpr int N_DERIV_OUTPUTS = 4;

// rhs_id values; must match metal_kernel.metal
constexpr int RHS_BOOZER_VACUUM = 0;
constexpr int RHS_BOOZER = 1;
constexpr int RHS_CARTESIAN_VACUUM = 2;
constexpr int RHS_BOOZER_VACUUM_SAW = 3;
constexpr int RHS_BOOZER_NOK_SAW = 4;

// Interpolated quantities per grid point; must match n_interpolants in
// metal_kernel.metal.
constexpr int n_interpolants(int rhs_id) {
    if (rhs_id == RHS_BOOZER_VACUUM_SAW || rhs_id == RHS_BOOZER_NOK_SAW) {
        return 10;
    }
    return rhs_id == RHS_BOOZER_VACUUM ? 6 : rhs_id == RHS_CARTESIAN_VACUUM ? 7 : 12;
}

// Flux functions among the interpolants, in slots 4 onwards; must match
// n_flux_functions in metal_kernel.metal.
constexpr int n_flux_functions(int rhs_id) {
    if (rhs_id == RHS_BOOZER_VACUUM_SAW || rhs_id == RHS_BOOZER_NOK_SAW) {
        return 6;
    }
    return rhs_id == RHS_BOOZER_VACUUM ? 2 : rhs_id == RHS_BOOZER ? 5 : 0;
}

// Must match the struct of the same name in metal_kernel.metal.
struct TraceParams {
    float grid_ranges[12];
    float mass;
    float charge;
    float atol;
    float rtol;
    float v_total;
    float psi0;
    float inv_psi0_charge;
    int n_x2;
    int n_x3;
    int nparticles;
    int rhs_id;
    int max_steps;
    int rescale_abstol;
    float inv_psi0;
    float saw_srange[4];
    float saw_omega;
    int saw_nharmonics;
    int coll_n_species;
    uint32_t coll_seed[2];
};

// The interpolants of a trace's table; must match n_table_interpolants in
// metal_kernel.metal: a collisional Cartesian table adds the flux label.
int n_table_interpolants(const TraceParams& params) {
    const bool label =
        params.rhs_id == RHS_CARTESIAN_VACUUM && params.coll_n_species > 0;
    return n_interpolants(params.rhs_id) + (label ? 1 : 0);
}

// The wave data buffer of the SAW kernels: m, then n, then the profiles. A
// kernel without waves never reads it, but Metal wants every declared buffer
// bound, so it then gets this one-element stand-in.
const vector<float> NO_WAVES = {0.0f};

// The background buffer of a collisional trace (pack_backgrounds); a
// collisionless one binds this stand-in.
const vector<float> NO_COLLISIONS = {0.0f};

[[noreturn]] void throw_no_fp64(const char* name) {
    throw std::runtime_error(
        std::string(name) +
        ": the Metal GPU backend is single precision only, because Apple GPUs "
        "have no float64. Build the CATAPULT field with precision=\"single\".");
}

// True when the env var is set to anything except "", "0", "false", or "off"
// (case-insensitive), so VAR=0 disables a knob rather than enabling it.
bool env_flag(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && strcmp(v, "0") != 0 &&
           strcasecmp(v, "false") != 0 && strcasecmp(v, "off") != 0;
}

// GPU time each trace dispatch aims for. While the display is on, macOS kills
// a command buffer that holds the GPU long enough to stall the window server
// ("Impacting Interactivity"; an M1 Pro hit it in a conservation benchmark
// whose 1000-step dispatches run 0.8 s on an M4, so a fixed step count is
// unsafe: dispatch time grows with the table size, the particle count, and
// the tolerance). Each dispatch costs 1-4 ms of host round trip and GPU
// drain on an M4, about 6% of tracing time at this target.
constexpr double TARGET_DISPATCH_S = 0.05;
// The first dispatch's steps, short for any workload; later ones adapt.
constexpr int FIRST_DISPATCH_STEPS = 8;
// Bound on the int step counter, never reached at the target time.
constexpr int MAX_DISPATCH_STEPS = 1 << 20;

// DP5 steps per trace dispatch fixed by FIRM3D_METAL_MAX_STEPS, for
// experiments; 0 when unset, and dispatches then adapt to TARGET_DISPATCH_S.
int fixed_steps_per_dispatch() {
    static int value = [] {
        const char* env = std::getenv("FIRM3D_METAL_MAX_STEPS");
        int steps = env ? std::atoi(env) : 0;
        return steps > 0 ? steps : 0;
    }();
    return value;
}

// Steps for the next dispatch: the last one's, scaled to the target time.
// Particles only finish, so time per step falls during a trace and the
// scaling never overshoots; growth is capped at 2x against timer noise.
int next_dispatch_steps(int steps, double gpu_s) {
    double scaled = gpu_s > 0.0 ? steps * TARGET_DISPATCH_S / gpu_s : 2.0 * steps;
    return (int)std::clamp(std::min(scaled, 2.0 * steps), 1.0,
                           (double)MAX_DISPATCH_STEPS);
}

// Safety cap on steps per particle, so a step size collapsing to zero
// surfaces as an error instead of an endless host loop.
constexpr long MAX_TRACE_STEPS = 1000000000;

// Dispatch profiling, enabled with FIRM3D_METAL_PROFILE=1: sums each command
// buffer's GPU-busy interval (GPUStartTime..GPUEndTime) so kernel time can be
// separated from host-loop overhead (encode, commit, completion wait, the
// active-particle scan). Costs two property reads per dispatch when enabled.
struct ProfileStats {
    bool enabled = env_flag("FIRM3D_METAL_PROFILE");
    double gpu_s = 0.0;
};

ProfileStats& profile_stats() {
    static ProfileStats stats;
    return stats;
}

struct MetalContext {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> setup = nil;
    id<MTLComputePipelineState> trace = nil;       // collisionless
    id<MTLComputePipelineState> trace_coll = nil;  // collisional
    id<MTLComputePipelineState> test_interp = nil;
    id<MTLComputePipelineState> test_derivs = nil;
    id<MTLComputePipelineState> test_coll = nil;
};

id<MTLComputePipelineState> make_pipeline(id<MTLDevice> device, id<MTLLibrary> library,
                                          NSString* name,
                                          MTLFunctionConstantValues* constants = nil) {
    id<MTLFunction> fn = nil;
    if (constants != nil) {
        NSError* error = nil;
        fn = [library newFunctionWithName:name constantValues:constants error:&error];
    } else {
        fn = [library newFunctionWithName:name];
    }
    if (fn == nil) {
        throw std::runtime_error(std::string("Metal kernel not found: ") +
                                 [name UTF8String]);
    }
    NSError* error = nil;
    id<MTLComputePipelineState> pipeline =
        [device newComputePipelineStateWithFunction:fn error:&error];
    if (pipeline == nil) {
        throw std::runtime_error(std::string("Failed to build Metal pipeline for ") +
                                 [name UTF8String] + ": " +
                                 [[[error localizedDescription] description] UTF8String]);
    }
    // The kernels assume a 32-lane SIMD-group (one CUDA warp) for their
    // shuffles and ballots; every Apple-designed GPU satisfies this.
    if (pipeline.threadExecutionWidth != THREADS_PER_BLOCK) {
        throw std::runtime_error(
            "The Metal backend requires a GPU with a SIMD-group width of 32 "
            "(all Apple Silicon GPUs); this device reports " +
            std::to_string(pipeline.threadExecutionWidth));
    }
    if (profile_stats().enabled) {
        // maxTotalThreadsPerThreadgroup below the device maximum signals
        // register pressure limiting occupancy for this kernel
        fprintf(stderr,
                "[metal-profile] pipeline %s: maxThreadsPerThreadgroup %lu, "
                "staticThreadgroupMemory %lu B\n",
                [name UTF8String],
                (unsigned long)pipeline.maxTotalThreadsPerThreadgroup,
                (unsigned long)pipeline.staticThreadgroupMemoryLength);
    }
    return pipeline;
}

MetalContext& context() {
    static MetalContext ctx = [] {
        MetalContext c;
        c.device = MTLCreateSystemDefaultDevice();
        if (c.device == nil) {
            throw std::runtime_error("No Metal GPU device is available");
        }
        c.queue = [c.device newCommandQueue];

        MTLCompileOptions* options = [MTLCompileOptions new];
        // IEEE-conformant float math by default, matching the CUDA kernels.
        // FIRM3D_METAL_FAST_MATH=1 compiles with relaxed math (FMA
        // contraction, reassociation, faster transcendentals) for
        // experiments; trajectories then differ from the safe build at the
        // roundoff level, so validate against the CPU tracer before trusting
        // results from it.
        options.mathMode = env_flag("FIRM3D_METAL_FAST_MATH")
                         ? MTLMathModeRelaxed : MTLMathModeSafe;
        NSError* error = nil;
        NSString* src = [NSString stringWithUTF8String:FIRM3D_METAL_KERNEL_SOURCE];
        id<MTLLibrary> library = [c.device newLibraryWithSource:src
                                                        options:options
                                                          error:&error];
        if (library == nil) {
            throw std::runtime_error(
                std::string("Failed to compile the Metal kernels: ") +
                [[[error localizedDescription] description] UTF8String]);
        }
        c.setup = make_pipeline(c.device, library, @"setup_boozer");
        // trace_boozer twice, specialised on its COLLISIONAL function constant
        for (bool collisional : {false, true}) {
            MTLFunctionConstantValues* constants = [MTLFunctionConstantValues new];
            [constants setConstantValue:&collisional type:MTLDataTypeBool atIndex:0];
            (collisional ? c.trace_coll : c.trace) =
                make_pipeline(c.device, library, @"trace_boozer", constants);
        }
        c.test_interp = make_pipeline(c.device, library, @"test_interp_boozer");
        c.test_derivs = make_pipeline(c.device, library, @"test_derivs_boozer");
        c.test_coll = make_pipeline(c.device, library, @"test_collisions");
        return c;
    }();
    return ctx;
}

id<MTLBuffer> make_buffer(id<MTLDevice> device, size_t bytes, const void* data,
                          const char* what) {
    if (bytes > device.maxBufferLength) {
        throw std::runtime_error(
            std::string(what) + " needs " + std::to_string(bytes) +
            " bytes, more than this GPU's maximum buffer size of " +
            std::to_string(device.maxBufferLength) +
            " bytes; reduce the interpolation resolution");
    }
    id<MTLBuffer> buffer =
        data ? [device newBufferWithBytes:data length:bytes
                                  options:MTLResourceStorageModeShared]
             : [device newBufferWithLength:bytes
                                   options:MTLResourceStorageModeShared];
    if (buffer == nil) {
        throw std::runtime_error(std::string("Failed to allocate ") +
                                 std::to_string(bytes) + " bytes for " + what +
                                 "; reduce the interpolation resolution or the "
                                 "number of particles");
    }
    return buffer;
}

// Throw unless the table holds every cell its grid needs, and the kernels'
// 32-bit table offsets can address all of them. A Boozer table may be longer
// than needed: CatapultBoozerField pads it to whole pages.
void check_table_size(size_t n_floats, const TraceParams& params) {
    const int n = n_table_interpolants(params);
    const size_t n_x1 = ((size_t)params.grid_ranges[2] - 1) / 3;
    const size_t n_x2 = params.n_x2, n_x3 = params.n_x3;
    const size_t needed = 64 * (size_t)n * n_x1 * n_x2 * n_x3;
    if (needed > (size_t)std::numeric_limits<int>::max()) {
        throw std::runtime_error(
            "The field table's grid of " + std::to_string(n_x1) + " x " +
            std::to_string(n_x2) + " x " + std::to_string(n_x3) + " cells needs " +
            std::to_string(needed) + " values, more than the Metal kernels can "
            "index (2^31 - 1); reduce the interpolation resolution");
    }
    if (n_floats < needed) {
        throw std::runtime_error(
            "The field table holds " + std::to_string(n_floats) +
            " values, fewer than the " + std::to_string(needed) + " its grid of " +
            std::to_string(n_x1) + " x " + std::to_string(n_x2) + " x " +
            std::to_string(n_x3) + " cells with " + std::to_string(n) +
            " interpolants needs");
    }
}

// The kernels interpolate a Boozer table's flux functions (G, I, iota and
// their s derivatives) in s alone, from the cells at theta = zeta = 0, so
// throw unless each takes the same value, to within float32 rounding, at
// every theta and zeta. Checks the nodes on every third grid line in theta
// and zeta (each cell's corner, node (ii, 0, 0)), which costs about 1/16 of
// a pass over those functions' share of the table. Call check_table_size
// first.
void check_flux_functions(const float* data, const TraceParams& params) {
    const int n_flux = n_flux_functions(params.rhs_id);
    if (n_flux == 0) {
        return;
    }
    const int n = n_interpolants(params.rhs_id);
    const size_t n_x1 = ((size_t)params.grid_ranges[2] - 1) / 3;
    const size_t n_x2 = params.n_x2, n_x3 = params.n_x3;
    const char* names[6] = {"G", "dG/ds", "I", "dI/ds", "iota", "diota/ds"};
    const bool vacuum = params.rhs_id == RHS_BOOZER_VACUUM;
    for (size_t i = 0; i < n_x1; ++i) {
        for (int f = 0; f < n_flux; ++f) {
            const size_t zz = 4 + f;
            const float* ref = data + 64 * n * (i * n_x2 * n_x3) + 64 * zz;
            for (size_t jk = 1; jk < n_x2 * n_x3; ++jk) {
                const float* cell = ref + 64 * n * jk;
                for (int ii = 0; ii < 4; ++ii) {
                    const float a = ref[16 * ii], b = cell[16 * ii];
                    const float tol = 4 * FLT_EPSILON * fmaxf(fabsf(a), fabsf(b));
                    if (!(fabsf(a - b) <= tol)) {
                        const char* name = vacuum && f == 1 ? "iota" : names[f];
                        throw std::runtime_error(
                            std::string("The field table's ") + name +
                            " varies over the flux surface in radial cell " +
                            std::to_string(i) + " (" + std::to_string(a) + " vs " +
                            std::to_string(b) +
                            "); the Metal backend needs it to be a flux function");
                    }
                }
            }
        }
    }
}

// The read-only table whose flux functions last passed check_flux_functions,
// and the grid it passed with. A CatapultBoozerField's table is read-only
// and passed again on every launch (once per saved interval in a
// conservation trace), and the check reads an appreciable share of it (26 ms
// for an 805 MB table): a read-only array still alive cannot have changed,
// nor can another table take its memory. Held weakly, so that it keeps no
// table alive; allocated once and never freed, as a static Python object
// would be destroyed after the interpreter.
struct CheckedTable {
    py::object array_ref;  // a weakref to the array, or None
    int rhs_id = -1;
    int n_x2 = 0;
    int n_x3 = 0;
    float grid_ranges[12] = {};
};

CheckedTable& checked_table() {
    static CheckedTable* checked = new CheckedTable{py::none()};
    return *checked;
}

bool same_grid(const CheckedTable& c, const TraceParams& params) {
    return c.rhs_id == params.rhs_id && c.n_x2 == params.n_x2 &&
           c.n_x3 == params.n_x3 &&
           std::equal(std::begin(c.grid_ranges), std::end(c.grid_ranges),
                      std::begin(params.grid_ranges));
}

// check_flux_functions, skipped for the read-only table it last passed with
// the same grid
void check_flux_functions_once(py::array_t<float>& quad_pts,
                               const TraceParams& params) {
    CheckedTable& c = checked_table();
    if (!c.array_ref.is_none() && c.array_ref().is(quad_pts) && same_grid(c, params)) {
        return;
    }
    check_flux_functions(quad_pts.data(), params);
    if (quad_pts.writeable()) {
        return;  // it may change before the next launch
    }
    c.array_ref = py::weakref(quad_pts);
    c.rhs_id = params.rhs_id;
    c.n_x2 = params.n_x2;
    c.n_x3 = params.n_x3;
    std::copy(std::begin(params.grid_ranges), std::end(params.grid_ranges),
              std::begin(c.grid_ranges));
}

// The field table is the one large input, passed again on every launch, so
// the GPU reads it in place when Metal allows that: memory that starts on a
// page boundary and spans whole pages, as CatapultBoozerField allocates its
// table. Any other array is copied. The caller holds the array for the whole
// launch, and the kernels only read it. params must hold the grid and rhs_id.
id<MTLBuffer> table_buffer(id<MTLDevice> device, py::array_t<float>& quad_pts,
                           const TraceParams& params) {
    const float* data = quad_pts.data();
    check_table_size((size_t)quad_pts.size(), params);
    check_flux_functions_once(quad_pts, params);
    const size_t bytes = quad_pts.size() * sizeof(float);
    const size_t page = (size_t)getpagesize();
    id<MTLBuffer> buffer = nil;
    if (bytes > 0 && bytes % page == 0 && (uintptr_t)data % page == 0 &&
        bytes <= device.maxBufferLength) {
        buffer = [device newBufferWithBytesNoCopy:const_cast<float*>(data)
                                           length:bytes
                                          options:MTLResourceStorageModeShared
                                      deallocator:nil];
    }
    if (profile_stats().enabled) {
        fprintf(stderr, "[metal-profile] field table: %zu bytes, %s\n", bytes,
                buffer != nil ? "read in place" : "copied");
    }
    return buffer != nil ? buffer
                         : make_buffer(device, bytes, data, "the field table");
}

// Run one dispatch to completion; returns its GPU-busy time in seconds.
double run_command(id<MTLCommandQueue> queue, id<MTLComputePipelineState> pipeline,
                   NSArray<id<MTLBuffer>>* buffers, const TraceParams& params,
                   int params_index, int nblocks) {
    // a pool per dispatch: the command buffer and encoder are autoreleased,
    // and a long trace runs thousands of dispatches inside one outer pool
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pipeline];
        for (NSUInteger i = 0; i < buffers.count; ++i) {
            [enc setBuffer:buffers[i] offset:0 atIndex:i];
        }
        [enc setBytes:&params length:sizeof(TraceParams) atIndex:params_index];
        [enc dispatchThreadgroups:MTLSizeMake(nblocks, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(THREADS_PER_BLOCK, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error != nil) {
            throw std::runtime_error(
                std::string("Metal command buffer failed: ") +
                [[[cb.error localizedDescription] description] UTF8String]);
        }
        const double gpu_s = cb.GPUEndTime - cb.GPUStartTime;
        ProfileStats& prof = profile_stats();
        if (prof.enabled) {
            prof.gpu_s += gpu_s;
        }
        return gpu_s;
    }
}

// Capture one trace dispatch into an Xcode .gputrace document (for the Metal
// debugger's occupancy and limiter counters), enabled by pointing
// FIRM3D_METAL_CAPTURE at the output path. Programmatic capture outside
// Xcode additionally requires MTL_CAPTURE_ENABLED=1 in the environment.
// Returns the dispatch's GPU-busy time, as run_command does.
double capture_dispatch(id<MTLCommandQueue> queue, id<MTLComputePipelineState> pipeline,
                        NSArray<id<MTLBuffer>>* buffers, const TraceParams& params,
                        int params_index, int nblocks, const char* path) {
    MTLCaptureManager* mgr = [MTLCaptureManager sharedCaptureManager];
    MTLCaptureDescriptor* desc = [[MTLCaptureDescriptor alloc] init];
    desc.captureObject = queue;
    desc.destination = MTLCaptureDestinationGPUTraceDocument;
    desc.outputURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
    NSError* error = nil;
    if (![mgr startCaptureWithDescriptor:desc error:&error]) {
        fprintf(stderr,
                "[metal-profile] GPU capture failed (set MTL_CAPTURE_ENABLED=1): "
                "%s\n",
                error != nil ? [[error localizedDescription] UTF8String]
                             : "no error details");
        return run_command(queue, pipeline, buffers, params, params_index, nblocks);
    }
    double gpu_s;
    try {
        gpu_s = run_command(queue, pipeline, buffers, params, params_index, nblocks);
    } catch (...) {
        [mgr stopCapture];
        throw;
    }
    [mgr stopCapture];
    fprintf(stderr, "[metal-profile] wrote GPU capture to %s\n", path);
    return gpu_s;
}

// Fill grid_ranges (start, end, n_pts, 1/grid_size per coordinate) and the
// cell counts from the double-precision ranges, as the CUDA host does.
void fill_grid(TraceParams& params, const double* x1, const double* x2,
               const double* x3) {
    const double* ranges[3] = {x1, x2, x3};
    for (int c = 0; c < 3; ++c) {
        double inv = (ranges[c][2] - 1) / (ranges[c][1] - ranges[c][0]);
        params.grid_ranges[4*c + 0] = (float)ranges[c][0];
        params.grid_ranges[4*c + 1] = (float)ranges[c][1];
        params.grid_ranges[4*c + 2] = (float)ranges[c][2];
        params.grid_ranges[4*c + 3] = (float)inv;
    }
    params.n_x2 = ((int)x2[2] - 1) / 3;
    params.n_x3 = ((int)x3[2] - 1) / 3;
}

// The parameters every kernel reads: the grid, the species, the particle
// count and the right-hand side. Boozer callers add the flux (set_flux),
// tracing ones the tolerance (set_tolerance); the rest stays zero.
TraceParams make_params(const double* x1, const double* x2, const double* x3,
                        double m, double q, double v_total, int nparticles,
                        int rhs_id) {
    TraceParams params = {};
    fill_grid(params, x1, x2, x3);
    params.mass = (float)m;
    params.charge = (float)q;
    params.v_total = (float)v_total;
    params.nparticles = nparticles;
    params.rhs_id = rhs_id;
    return params;
}

// The Boozer kernels' flux: psi0 and 1/(psi0 q), in double as CUDA does.
void set_flux(TraceParams& params, double psi0, double q) {
    params.psi0 = (float)psi0;
    params.inv_psi0_charge = (float)(1.0 / (psi0 * q));
}

// A trace's tolerance (atol = rtol), atol rescaled for v_par as in CUDA.
void set_tolerance(TraceParams& params, double tol) {
    params.atol = (float)tol;
    params.rtol = (float)tol;
    params.rescale_abstol = 1;
}

// A float32 copy of a double array, as the kernels read it.
py::array_t<float> to_float(py::array_t<double>& x) {
    py::array_t<float> out(x.size());
    const double* in = x.data();
    float* o = out.mutable_data();
    for (py::ssize_t i = 0; i < x.size(); ++i) {
        o[i] = (float)in[i];
    }
    return out;
}

template <typename T>
T* array_ptr(py::array_t<T>& x) {
    return static_cast<T*>(x.request().ptr);
}

// Set the SAW parameters and pack the waves into the kernels' data buffer
// (saw_m, saw_n, then saw_phihats as (n_pts, nharmonics) row-major), as the
// CUDA host uploads them; the profile grid's spacing is computed in double,
// as there. Throws if the arrays disagree with nharmonics or the grid.
vector<float> pack_waves(TraceParams& params, const char* name, double saw_omega,
                         py::array_t<double>& saw_srange, py::array_t<int>& saw_m,
                         py::array_t<int>& saw_n, py::array_t<float>& saw_phihats,
                         int saw_nharmonics) {
    if (saw_srange.size() != 3) {
        throw std::runtime_error(std::string(name) +
                                 ": saw_srange needs (start, end, n_pts), 3 entries");
    }
    const double* sr = array_ptr(saw_srange);
    const long nh = saw_nharmonics;
    const long ns = (long)sr[2];
    if (nh < 0 || saw_m.size() != nh || saw_n.size() != nh ||
        (nh > 0 && (ns < 2 || saw_phihats.size() != ns * nh))) {
        throw std::runtime_error(
            std::string(name) + ": the waves' arrays disagree: saw_srange needs "
            "(start, end, n_pts) with n_pts >= 2, saw_m and saw_n "
            "saw_nharmonics entries, and saw_phihats n_pts * saw_nharmonics");
    }
    params.saw_srange[0] = (float)sr[0];
    params.saw_srange[1] = (float)sr[1];
    params.saw_srange[2] = (float)sr[2];
    params.saw_srange[3] = (float)((sr[1] - sr[0]) / (sr[2] - 1));
    params.saw_omega = (float)saw_omega;
    params.saw_nharmonics = saw_nharmonics;

    vector<float> waves;
    waves.reserve(2 * nh + saw_phihats.size() + 1);
    const int* m_arr = array_ptr(saw_m);
    const int* n_arr = array_ptr(saw_n);
    for (long i = 0; i < nh; ++i) {
        waves.push_back((float)m_arr[i]);
    }
    for (long i = 0; i < nh; ++i) {
        waves.push_back((float)n_arr[i]);
    }
    const float* phihats = array_ptr(saw_phihats);
    waves.insert(waves.end(), phihats, phihats + saw_phihats.size());
    if (waves.empty()) {
        waves.push_back(0.0f); // no harmonics: a buffer must still be bound
    }
    return waves;
}

// Layout of the kernels' coll buffer: COLL_HEADER floats per species, then
// the profiles. Must match the COLL_* constants in metal_kernel.metal.
constexpr int COLL_HEADER = 9;

// Set the collision parameters and pack the backgrounds into the kernels'
// coll buffer for a test particle of mass m_a and charge q_a. Every constant
// combination of SI quantities is formed here in double and rounded to float
// once: several (q_a^2 q_b^2 is about 1e-75) lie outside float32's range,
// though the coefficients the kernel forms from them do not. The profiles
// are stored as (n [m^-3], T [J]) samples on each species' uniform grid.
vector<float> pack_backgrounds(TraceParams& params, const char* name,
                               const vector<ThermalBackground>& backgrounds,
                               double m_a, double q_a, unsigned long long seed) {
    const int n_species = (int)backgrounds.size();
    if (n_species < 1 || n_species > COLL_MAX_SPECIES) {
        throw std::runtime_error(std::string(name) + ": needs 1 to " +
                                 std::to_string(COLL_MAX_SPECIES) +
                                 " background species, got " +
                                 std::to_string(n_species));
    }
    vector<float> coll(COLL_HEADER * n_species);
    for (int ib = 0; ib < n_species; ++ib) {
        const ThermalBackground& bg = backgrounds[ib];
        const size_t n_pts = bg.s_grid.size();
        if (n_pts < 2 || bg.n_grid.size() != n_pts || bg.T_grid.size() != n_pts ||
            n_pts >= (1u << 24)) {
            throw std::runtime_error(
                std::string(name) + ": background " + std::to_string(ib) +
                " needs between 2 and 2^24 samples, equal in s, n and T");
        }
        const double m_b = bg.mass, q_b = bg.charge;
        const double m_r = m_a * m_b / (m_a + m_b);
        float* h = coll.data() + COLL_HEADER * ib;
        h[0] = (float)(q_a * q_a * q_b * q_b /
                       (4.0 * M_PI * COLL_EPSILON0 * COLL_EPSILON0 * m_a * m_a));
        h[1] = (float)(q_b * q_b / COLL_EPSILON0);
        h[2] = (float)(2.0 / m_b);
        h[3] = (float)(std::abs(q_a * q_b) / (4.0 * M_PI * COLL_EPSILON0 * m_r));
        h[4] = (float)(COLL_HBAR / (2.0 * m_r));
        h[5] = (float)bg.s_grid.front();
        h[6] = (float)((bg.s_grid.back() - bg.s_grid.front()) / (double)(n_pts - 1));
        h[7] = (float)n_pts;
        h[8] = (float)coll.size(); // exact: checked below
        for (size_t j = 0; j < n_pts; ++j) {
            coll.push_back((float)bg.n_grid[j]);
            coll.push_back((float)(bg.T_grid[j] * COLL_EV_TO_J));
        }
    }
    if (coll.size() >= (1u << 24)) {
        throw std::runtime_error(std::string(name) +
                                 ": the background profiles hold too many samples");
    }
    params.coll_n_species = n_species;
    params.coll_seed[0] = (uint32_t)(seed & 0xFFFFFFFFull);
    params.coll_seed[1] = (uint32_t)(seed >> 32);
    return coll;
}

} // namespace

// The declarations these specializations satisfy live in tracing.h under
// USE_METAL; signatures must match the CUDA primary template exactly.
#include "tracing.h"

const char* metal_sources_sha256() {
    return FIRM3D_METAL_SOURCES_SHA256;
}

// One trace on the GPU of nparticles from their three position coordinates
// ((x1, x2, zeta) in Boozer coordinates, (x, y, z) in Cartesian ones) and
// parallel speeds, with params set for the field and RHS; shared by the
// Boozer and Cartesian entry points. Returns the (nparticles, 7) rows
// (t, three coordinates, vpar, dt, mu); a collisional trace (params with
// coll_n_species > 0 and coll from pack_backgrounds) appends the speed v.
static vector<float> trace_on_gpu(py::array_t<float>& quad_pts, TraceParams params,
                                  py::array_t<float>& init_pos,
                                  py::array_t<float>& vtang,
                                  py::array_t<double>& tmax,
                                  py::array_t<float>& dt_in,
                                  py::array_t<float>& mu_in, int nparticles,
                                  const vector<float>& waves = NO_WAVES,
                                  const vector<float>& coll = NO_COLLISIONS) {
    @autoreleasepool {
        MetalContext& ctx = context();

        const int fixed_steps = fixed_steps_per_dispatch();
        params.max_steps = fixed_steps > 0 ? fixed_steps : FIRST_DISPATCH_STEPS;

        // interleave the three position coordinates with vpar into the state buffer
        float* pos_arr = array_ptr(init_pos);
        float* vtang_arr = array_ptr(vtang);
        vector<float> state(4 * (size_t)nparticles);
        for (int i = 0; i < nparticles; ++i) {
            for (int j = 0; j < 3; ++j) {
                state[4*i + j] = pos_arr[3*i + j];
            }
            state[4*i + 3] = vtang_arr[i];
        }

        double* tmax_arr = array_ptr(tmax);
        vector<float> tmax_f(nparticles);
        for (int i = 0; i < nparticles; ++i) {
            tmax_f[i] = (float)tmax_arr[i];
        }

        int nblocks = nparticles / PARTICLES_PER_BLOCK + 1;
        size_t n = (size_t)nparticles;

        id<MTLBuffer> state_b = make_buffer(ctx.device, 4*n*sizeof(float),
                                            state.data(), "the particle state");
        id<MTLBuffer> quad_b = table_buffer(ctx.device, quad_pts, params);
        id<MTLBuffer> derivs_b = make_buffer(
            ctx.device,
            (size_t)nblocks*PARTICLES_PER_BLOCK*7*N_DERIV_OUTPUTS*sizeof(float),
            nullptr, "the derivative scratch space");
        id<MTLBuffer> mu_b = make_buffer(ctx.device, n*sizeof(float),
                                         array_ptr(mu_in), "mu");
        id<MTLBuffer> tmax_b = make_buffer(ctx.device, n*sizeof(float), tmax_f.data(),
                                           "tmax");
        id<MTLBuffer> t_b = make_buffer(ctx.device, n*sizeof(float), nullptr, "t");
        // the clock's compensation term (trace_boozer's Kahan sum), from 0
        id<MTLBuffer> t_lo_b = make_buffer(ctx.device, n*sizeof(float), nullptr,
                                           "t_lo");
        id<MTLBuffer> dt_b = make_buffer(ctx.device, n*sizeof(float),
                                         array_ptr(dt_in), "dt");
        id<MTLBuffer> dtmax_b = make_buffer(ctx.device, n*sizeof(float), nullptr,
                                            "dtmax");
        id<MTLBuffer> left_b = make_buffer(ctx.device, n*sizeof(uint8_t), nullptr,
                                           "the loss flags");
        id<MTLBuffer> waves_b = make_buffer(ctx.device, waves.size()*sizeof(float),
                                            waves.data(), "the waves");
        memset(t_b.contents, 0, n*sizeof(float));
        memset(t_lo_b.contents, 0, n*sizeof(float));
        memset(left_b.contents, 0, n*sizeof(uint8_t));
        // collisional traces: the backgrounds, then each particle's Philox
        // draw count (from 0) and speed (from v_total); collisionless ones
        // bind one-element stand-ins the kernel never reads
        const bool collisional = params.coll_n_species > 0;
        const size_t n_coll = collisional ? n : 1;
        id<MTLBuffer> coll_b = make_buffer(ctx.device, coll.size()*sizeof(float),
                                           coll.data(), "the collision backgrounds");
        id<MTLBuffer> draws_b = make_buffer(ctx.device, n_coll*sizeof(uint32_t),
                                            nullptr, "the random draw counts");
        memset(draws_b.contents, 0, n_coll*sizeof(uint32_t));
        vector<float> v_tot(n_coll, params.v_total);
        id<MTLBuffer> v_tot_b = make_buffer(ctx.device, n_coll*sizeof(float),
                                            v_tot.data(), "the speeds");

        run_command(ctx.queue, ctx.setup,
                    @[state_b, quad_b, mu_b, dt_b, dtmax_b, t_b, derivs_b], params, 7,
                    nblocks);

        // the waves sit at index 10, after the parameters at 9, which
        // run_command sets by value; index 9 holds a stand-in buffer that
        // setBytes then replaces
        NSArray<id<MTLBuffer>>* trace_buffers =
            @[state_b, quad_b, derivs_b, mu_b, tmax_b, t_b, dt_b, dtmax_b, left_b,
              waves_b, waves_b, coll_b, draws_b, v_tot_b, t_lo_b];
        id<MTLComputePipelineState> trace = collisional ? ctx.trace_coll : ctx.trace;
        const float* t_host = (const float*)t_b.contents;
        const float* dt_host = (const float*)dt_b.contents;
        const uint8_t* left_host = (const uint8_t*)left_b.contents;
        ProfileStats& prof = profile_stats();
        const double prof_gpu0 = prof.gpu_s;
        const auto wall0 = std::chrono::steady_clock::now();
        long dispatches = 0;
        long steps = 0;  // per particle, at most
        int most_steps = 0;
        double longest_s = 0.0;
        while (true) {
            long active = 0;
            for (int i = 0; i < nparticles; ++i) {
                if (std::isnan(dt_host[i])) {  // the kernel's mark (trace_step)
                    throw std::runtime_error(
                        "Metal tracing: particle " + std::to_string(i) +
                        " hit a non-finite step error at t = " +
                        std::to_string(t_host[i]) +
                        " s (a NaN or infinite field or RHS, e.g. a start on the "
                        "magnetic axis)");
                }
                active += (!left_host[i] && t_host[i] < tmax_f[i]) ? 1 : 0;
            }
            if (active == 0) {
                break;
            }
            if (steps >= MAX_TRACE_STEPS) {
                throw std::runtime_error(
                    "Metal tracing did not finish after " +
                    std::to_string(MAX_TRACE_STEPS) +
                    " steps; the step size has likely collapsed");
            }
            ++dispatches;
            steps += params.max_steps;
            most_steps = std::max(most_steps, params.max_steps);
            // capture the second dispatch: past start-up transients, still
            // early enough that nearly all particles are active
            static const char* capture_path = std::getenv("FIRM3D_METAL_CAPTURE");
            double gpu_s;
            if (capture_path != nullptr && dispatches == 2) {
                gpu_s = capture_dispatch(ctx.queue, trace, trace_buffers, params,
                                         9, nblocks, capture_path);
                capture_path = nullptr;
            } else {
                gpu_s = run_command(ctx.queue, trace, trace_buffers, params, 9,
                                    nblocks);
            }
            longest_s = std::max(longest_s, gpu_s);
            if (fixed_steps == 0) {
                params.max_steps = next_dispatch_steps(params.max_steps, gpu_s);
            }
        }
        if (prof.enabled) {
            double wall = std::chrono::duration<double>(
                              std::chrono::steady_clock::now() - wall0)
                              .count();
            double gpu = prof.gpu_s - prof_gpu0;
            fprintf(stderr,
                    "[metal-profile] trace: %d particles, %ld dispatches of up to %d "
                    "steps, longest %.1f ms, GPU busy %.3f s, loop wall %.3f s "
                    "(GPU %.1f%%)\n",
                    nparticles, dispatches, most_steps, 1e3 * longest_s, gpu, wall,
                    wall > 0.0 ? 100.0 * gpu / wall : 0.0);
        }

        const float* state_host = (const float*)state_b.contents;
        const float* mu_host = (const float*)mu_b.contents;
        const float* v_host = (const float*)v_tot_b.contents;
        const int ncols = collisional ? 8 : 7;
        vector<float> out(ncols*n);
        for (int i = 0; i < nparticles; ++i) {
            out[ncols*i + 0] = t_host[i];
            for (int j = 0; j < 4; ++j) {
                out[ncols*i + 1 + j] = state_host[4*i + j];
            }
            out[ncols*i + 5] = dt_host[i];
            out[ncols*i + 6] = mu_host[i];
            if (collisional) {
                out[ncols*i + 7] = v_host[i];
            }
        }
        return out;
    }
}

template <>
vector<float> boozer_gpu_tracing<float>(py::array_t<float> quad_pts,
                                        py::array_t<double> srange,
                                        py::array_t<double> trange,
                                        py::array_t<double> zrange,
                                        py::array_t<float> stz_init, double m, double q,
                                        double vtotal, py::array_t<float> vtang,
                                        py::array_t<double> tmax, double tol,
                                        py::array_t<float> dt_in,
                                        py::array_t<float> mu_in, double psi0,
                                        int nparticles, bool vacuum) {
    TraceParams params =
        make_params(array_ptr(srange), array_ptr(trange), array_ptr(zrange), m, q,
                    vtotal, nparticles, vacuum ? RHS_BOOZER_VACUUM : RHS_BOOZER);
    set_flux(params, psi0, q);
    set_tolerance(params, tol);
    return trace_on_gpu(quad_pts, params, stz_init, vtang, tmax, dt_in, mu_in,
                        nparticles);
}

// Collisional Boozer tracing: boozer_gpu_tracing plus a Monte Carlo Coulomb
// collision kick after every accepted step (see the collisions section of
// metal_kernel.metal). Takes the CUDA entry point's arguments, with the field
// table in float; the initial mu always derives from vtotal, since
// collisions change it. Returns the (nparticles, 8) rows (t, x1, x2, zeta,
// vpar, dt, mu, v), in double as the CUDA entry point does.
vector<double> boozer_collision_gpu_tracing(
    py::array_t<float> quad_pts, py::array_t<double> srange, py::array_t<double> trange,
    py::array_t<double> zrange, py::array_t<double> stz_init, double m, double q,
    double vtotal, py::array_t<double> vtang, py::array_t<double> tmax, double tol,
    py::array_t<double> dt_in, double psi0, int nparticles,
    const vector<ThermalBackground>& backgrounds, bool vacuum,
    unsigned long long rng_seed) {
    TraceParams params =
        make_params(array_ptr(srange), array_ptr(trange), array_ptr(zrange), m, q,
                    vtotal, nparticles, vacuum ? RHS_BOOZER_VACUUM : RHS_BOOZER);
    set_flux(params, psi0, q);
    set_tolerance(params, tol);
    vector<float> coll = pack_backgrounds(params, "boozer_collision_gpu_tracing",
                                          backgrounds, m, q, rng_seed);

    const size_t n = (size_t)nparticles;
    if ((size_t)stz_init.size() != 3*n || (size_t)vtang.size() != n ||
        (size_t)tmax.size() != n || (size_t)dt_in.size() != n) {
        throw std::runtime_error(
            "boozer_collision_gpu_tracing: stz_init needs 3 values per particle, "
            "vtang, tmax and dt_in one each");
    }
    py::array_t<float> stz_f = to_float(stz_init), vtang_f = to_float(vtang),
                       dt_f = to_float(dt_in), mu_f(n);
    std::fill_n(mu_f.mutable_data(), n, -1.0f); // sentinel: derive mu from vtotal
    vector<float> out = trace_on_gpu(quad_pts, params, stz_f, vtang_f, tmax, dt_f, mu_f,
                                     nparticles, NO_WAVES, coll);
    return vector<double>(out.begin(), out.end());
}

vector<double> boozer_collision_gpu_tracing(
    py::array_t<double>, py::array_t<double>, py::array_t<double>, py::array_t<double>,
    py::array_t<double>, double, double, double, py::array_t<double>,
    py::array_t<double>, double, py::array_t<double>, double, int,
    const vector<ThermalBackground>&, bool, unsigned long long) {
    throw_no_fp64("boozer_collision_gpu_tracing");
}

// Collisional Cartesian tracing: cartesian_gpu_tracing plus the kick, which
// reads the background profiles at the flux label of the table's eighth
// column (CatapultCartesianField's flux_label), as CUDA's does. Initial
// conditions in double, as for the Boozer collisional entry point.
vector<double> cartesian_collision_gpu_tracing(
    py::array_t<float> quad_pts, py::array_t<double> rrange,
    py::array_t<double> phirange, py::array_t<double> zrange,
    py::array_t<double> xyz_init, double m, double q, double vtotal,
    py::array_t<double> vtang, py::array_t<double> tmax, double tol,
    py::array_t<double> dt_in, int nparticles,
    const vector<ThermalBackground>& backgrounds, unsigned long long rng_seed) {
    TraceParams params =
        make_params(array_ptr(rrange), array_ptr(phirange), array_ptr(zrange), m, q,
                    vtotal, nparticles, RHS_CARTESIAN_VACUUM);
    set_tolerance(params, tol);
    vector<float> coll = pack_backgrounds(params, "cartesian_collision_gpu_tracing",
                                          backgrounds, m, q, rng_seed);

    const size_t n = (size_t)nparticles;
    if ((size_t)xyz_init.size() != 3*n || (size_t)vtang.size() != n ||
        (size_t)tmax.size() != n || (size_t)dt_in.size() != n) {
        throw std::runtime_error(
            "cartesian_collision_gpu_tracing: xyz_init needs 3 values per particle, "
            "vtang, tmax and dt_in one each");
    }
    py::array_t<float> xyz_f = to_float(xyz_init), vtang_f = to_float(vtang),
                       dt_f = to_float(dt_in), mu_f(n);
    std::fill_n(mu_f.mutable_data(), n, -1.0f); // sentinel: derive mu from vtotal
    vector<float> out = trace_on_gpu(quad_pts, params, xyz_f, vtang_f, tmax, dt_f, mu_f,
                                     nparticles, NO_WAVES, coll);
    return vector<double>(out.begin(), out.end());
}

vector<double> cartesian_collision_gpu_tracing(
    py::array_t<double>, py::array_t<double>, py::array_t<double>, py::array_t<double>,
    py::array_t<double>, double, double, double, py::array_t<double>,
    py::array_t<double>, double, py::array_t<double>, int,
    const vector<ThermalBackground>&, unsigned long long) {
    throw_no_fp64("cartesian_collision_gpu_tracing");
}

// The collision kernels' building blocks on n_items inputs, for the tests:
// mode 0 Philox4x32-10, 1 the Chandrasekhar functions, 2 the coefficients,
// 3 repeated kicks, 4 the normal pairs (see test_collisions in
// metal_kernel.metal for each mode's inputs and outputs). The backgrounds,
// test particle and seed configure modes 2 to 4. Returns (out_f, out_u).
py::tuple test_gpu_collisions(int mode, py::array_t<float> in_f,
                              py::array_t<uint32_t> in_u, int n_items,
                              const vector<ThermalBackground>& backgrounds, double m,
                              double q, unsigned long long rng_seed) {
    static const int widths[5][4] = {
        // in_f, in_u, out_f, out_u per item
        {0, 6, 0, 4}, {1, 0, 3, 0}, {2, 0, 6, 0}, {5, 0, 2, 1}, {0, 2, 2, 0}};
    if (mode < 0 || mode > 4 || n_items < 1) {
        throw std::runtime_error("test_gpu_collisions: mode must be 0 to 4, n_items >= 1");
    }
    const int* w = widths[mode];
    if (in_f.size() < (long)w[0]*n_items || in_u.size() < (long)w[1]*n_items) {
        throw std::runtime_error("test_gpu_collisions: inputs too short for n_items");
    }
    @autoreleasepool {
        MetalContext& ctx = context();
        TraceParams params = {};
        params.mass = (float)m;
        params.charge = (float)q;
        params.nparticles = n_items;
        vector<float> coll = backgrounds.empty()
            ? NO_COLLISIONS
            : pack_backgrounds(params, "test_gpu_collisions", backgrounds, m, q, rng_seed);
        params.coll_seed[0] = (uint32_t)(rng_seed & 0xFFFFFFFFull);
        params.coll_seed[1] = (uint32_t)(rng_seed >> 32);
        const size_t n = (size_t)n_items;
        auto buffer = [&](size_t count, size_t size, const void* data, const char* what) {
            return make_buffer(ctx.device, std::max<size_t>(count, 1)*size,
                               count > 0 ? data : nullptr, what);
        };
        id<MTLBuffer> in_f_b = buffer(w[0]*n, sizeof(float), in_f.data(), "the inputs");
        id<MTLBuffer> in_u_b = buffer(w[1]*n, sizeof(uint32_t), in_u.data(), "the inputs");
        id<MTLBuffer> out_f_b = buffer(w[2]*n, sizeof(float), nullptr, "the outputs");
        id<MTLBuffer> out_u_b = buffer(w[3]*n, sizeof(uint32_t), nullptr, "the outputs");
        id<MTLBuffer> coll_b = make_buffer(ctx.device, coll.size()*sizeof(float),
                                           coll.data(), "the collision backgrounds");
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.test_coll];
        NSArray<id<MTLBuffer>>* buffers = @[in_f_b, in_u_b, out_f_b, out_u_b, coll_b];
        for (NSUInteger i = 0; i < buffers.count; ++i) {
            [enc setBuffer:buffers[i] offset:0 atIndex:i];
        }
        [enc setBytes:&params length:sizeof(TraceParams) atIndex:5];
        [enc setBytes:&mode length:sizeof(int) atIndex:6];
        [enc dispatchThreads:MTLSizeMake(n, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(THREADS_PER_BLOCK, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error != nil) {
            throw std::runtime_error(
                std::string("Metal command buffer failed: ") +
                [[[cb.error localizedDescription] description] UTF8String]);
        }
        return py::make_tuple(
            py::array_t<float>(w[2]*n, (const float*)out_f_b.contents),
            py::array_t<uint32_t>(w[3]*n, (const uint32_t*)out_u_b.contents));
    }
}

// Shared by boozer_saw_gpu_tracing and boozer_saw_nok_gpu_tracing: the
// Boozer trace with waves, from given magnetic moments (mu_in), which the
// waves leave conserved while they change the energy.
static vector<float> saw_tracing(const char* name, int rhs_id,
                                 py::array_t<float>& quad_pts,
                                 py::array_t<double>& srange,
                                 py::array_t<double>& trange,
                                 py::array_t<double>& zrange, double saw_omega,
                                 py::array_t<double>& saw_srange,
                                 py::array_t<int>& saw_m, py::array_t<int>& saw_n,
                                 py::array_t<float>& saw_phihats, int saw_nharmonics,
                                 py::array_t<float>& stz_init, double m, double q,
                                 double vtotal, py::array_t<float>& vtang,
                                 py::array_t<double>& tmax, double tol,
                                 py::array_t<float>& dt_in, py::array_t<float>& mu_in,
                                 double psi0, int nparticles) {
    TraceParams params = make_params(array_ptr(srange), array_ptr(trange),
                                     array_ptr(zrange), m, q, vtotal, nparticles,
                                     rhs_id);
    set_flux(params, psi0, q);
    params.inv_psi0 = (float)(1.0 / psi0);
    set_tolerance(params, tol);
    vector<float> waves = pack_waves(params, name, saw_omega, saw_srange, saw_m, saw_n,
                                     saw_phihats, saw_nharmonics);
    return trace_on_gpu(quad_pts, params, stz_init, vtang, tmax, dt_in, mu_in,
                        nparticles, waves);
}

template <>
vector<float> boozer_saw_gpu_tracing<float>(
    py::array_t<float> quad_pts, py::array_t<double> srange, py::array_t<double> trange,
    py::array_t<double> zrange, double saw_omega, py::array_t<double> saw_srange,
    py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<float> saw_phihats,
    int saw_nharmonics, py::array_t<float> stz_init, double m, double q, double vtotal,
    py::array_t<float> vtang, py::array_t<double> tmax, double tol,
    py::array_t<float> dt_in, py::array_t<float> mu_in, double psi0, int nparticles) {
    return saw_tracing("boozer_saw_gpu_tracing", RHS_BOOZER_VACUUM_SAW, quad_pts, srange,
                       trange, zrange, saw_omega, saw_srange, saw_m, saw_n, saw_phihats,
                       saw_nharmonics, stz_init, m, q, vtotal, vtang, tmax, tol, dt_in,
                       mu_in, psi0, nparticles);
}

template <>
vector<float> boozer_saw_nok_gpu_tracing<float>(
    py::array_t<float> quad_pts, py::array_t<double> srange, py::array_t<double> trange,
    py::array_t<double> zrange, double saw_omega, py::array_t<double> saw_srange,
    py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<float> saw_phihats,
    int saw_nharmonics, py::array_t<float> stz_init, double m, double q, double vtotal,
    py::array_t<float> vtang, py::array_t<double> tmax, double tol,
    py::array_t<float> dt_in, py::array_t<float> mu_in, double psi0, int nparticles) {
    return saw_tracing("boozer_saw_nok_gpu_tracing", RHS_BOOZER_NOK_SAW, quad_pts,
                       srange, trange, zrange, saw_omega, saw_srange, saw_m, saw_n,
                       saw_phihats, saw_nharmonics, stz_init, m, q, vtotal, vtang, tmax,
                       tol, dt_in, mu_in, psi0, nparticles);
}

template <>
vector<double> boozer_saw_gpu_tracing<double>(
    py::array_t<double>, py::array_t<double>, py::array_t<double>, py::array_t<double>,
    double, py::array_t<double>, py::array_t<int>, py::array_t<int>, py::array_t<double>,
    int, py::array_t<double>, double, double, double, py::array_t<double>,
    py::array_t<double>, double, py::array_t<double>, py::array_t<double>, double, int) {
    throw_no_fp64("boozer_saw_gpu_tracing");
}

template <>
vector<double> boozer_saw_nok_gpu_tracing<double>(
    py::array_t<double>, py::array_t<double>, py::array_t<double>, py::array_t<double>,
    double, py::array_t<double>, py::array_t<int>, py::array_t<int>, py::array_t<double>,
    int, py::array_t<double>, double, double, double, py::array_t<double>,
    py::array_t<double>, double, py::array_t<double>, py::array_t<double>, double, int) {
    throw_no_fp64("boozer_saw_nok_gpu_tracing");
}

template <>
vector<float> cartesian_gpu_tracing<float>(py::array_t<float> quad_pts,
                                           py::array_t<double> rrange,
                                           py::array_t<double> phirange,
                                           py::array_t<double> zrange,
                                           py::array_t<float> xyz_init, double m,
                                           double q, double vtotal,
                                           py::array_t<float> vtang,
                                           py::array_t<double> tmax, double tol,
                                           py::array_t<float> dt_in,
                                           py::array_t<float> mu_in,
                                           int nparticles) {
    TraceParams params =
        make_params(array_ptr(rrange), array_ptr(phirange), array_ptr(zrange), m, q,
                    vtotal, nparticles, RHS_CARTESIAN_VACUUM);
    set_tolerance(params, tol);
    return trace_on_gpu(quad_pts, params, xyz_init, vtang, tmax, dt_in, mu_in,
                        nparticles);
}

template <>
vector<double> cartesian_gpu_tracing<double>(py::array_t<double>, py::array_t<double>,
                                             py::array_t<double>, py::array_t<double>,
                                             py::array_t<double>, double, double,
                                             double, py::array_t<double>,
                                             py::array_t<double>, double,
                                             py::array_t<double>,
                                             py::array_t<double>, int) {
    throw_no_fp64("cartesian_gpu_tracing");
}

template <>
vector<double> boozer_gpu_tracing<double>(py::array_t<double>, py::array_t<double>,
                                          py::array_t<double>, py::array_t<double>,
                                          py::array_t<double>, double, double, double,
                                          py::array_t<double>, py::array_t<double>,
                                          double, py::array_t<double>,
                                          py::array_t<double>, double, int, bool) {
    throw_no_fp64("boozer_gpu_tracing");
}

template <>
py::array_t<float> test_gpu_interpolation<float>(py::array_t<float> quad_pts,
                                                 py::array_t<double> x1_range,
                                                 py::array_t<double> x2_range,
                                                 py::array_t<double> x3_range,
                                                 py::array_t<float> loc,
                                                 std::string coordinates,
                                                 int n_points) {
    @autoreleasepool {
        int rhs_id;
        if (coordinates == "boozer_vacuum") {
            rhs_id = RHS_BOOZER_VACUUM;
        } else if (coordinates == "boozer") {
            rhs_id = RHS_BOOZER;
        } else if (coordinates == "cartesian_vacuum") {
            rhs_id = RHS_CARTESIAN_VACUUM;
        } else if (coordinates == "boozer_saw_vacuum") {
            rhs_id = RHS_BOOZER_VACUUM_SAW;
        } else if (coordinates == "boozer_saw_nok") {
            rhs_id = RHS_BOOZER_NOK_SAW;
        } else {
            throw std::runtime_error("test_gpu_interpolation: coordinates '" +
                                     coordinates +
                                     "' are not implemented in the Metal backend");
        }
        int n = n_interpolants(rhs_id);

        MetalContext& ctx = context();

        // convert (s, theta), or (r, phi), to (x1, x2) in place, as the CUDA
        // host does
        float* loc_arr = array_ptr(loc);
        for (int i = 0; i < n_points; ++i) {
            float x1 = loc_arr[3*i] * cosf(loc_arr[3*i + 1]);
            float x2 = loc_arr[3*i] * sinf(loc_arr[3*i + 1]);
            loc_arr[3*i] = x1;
            loc_arr[3*i + 1] = x2;
        }

        TraceParams params = make_params(array_ptr(x1_range), array_ptr(x2_range),
                                         array_ptr(x3_range), 0.0, 0.0, 0.0, n_points,
                                         rhs_id);

        id<MTLBuffer> quad_b = table_buffer(ctx.device, quad_pts, params);
        id<MTLBuffer> loc_b = make_buffer(ctx.device, 3*(size_t)n_points*sizeof(float),
                                          loc_arr, "the evaluation points");
        id<MTLBuffer> out_b = make_buffer(ctx.device,
                                          (size_t)n*n_points*sizeof(float), nullptr,
                                          "the interpolation output");

        int nblocks = n_points / PARTICLES_PER_BLOCK + 1;
        run_command(ctx.queue, ctx.test_interp, @[quad_b, loc_b, out_b], params, 3,
                    nblocks);

        return py::array_t<float>((size_t)n*n_points, (const float*)out_b.contents);
    }
}

template <>
py::array_t<double> test_gpu_interpolation<double>(py::array_t<double>,
                                                   py::array_t<double>,
                                                   py::array_t<double>,
                                                   py::array_t<double>,
                                                   py::array_t<double>, std::string,
                                                   int) {
    throw_no_fp64("test_gpu_interpolation");
}

// The RHS at nparticles phase-space points, from their positions as
// (coordinate, angle, coordinate) and parallel speeds, with params set for the
// field and RHS: setup computes mu, then one stage evaluates the RHS. Shared
// by the Boozer, SAW and Cartesian test entry points; the SAW ones pass each
// point's time (the waves' phase) and the waves, the others leave t = 0.
static py::array_t<float> derivatives_on_gpu(py::array_t<float>& quad_pts,
                                             TraceParams params,
                                             py::array_t<float>& loc,
                                             py::array_t<float>& vpar,
                                             int n_points,
                                             const float* time = nullptr,
                                             const vector<float>& waves = NO_WAVES) {
    @autoreleasepool {
        MetalContext& ctx = context();

        float* loc_arr = array_ptr(loc);
        float* vpar_arr = array_ptr(vpar);
        vector<float> init_pos(4 * (size_t)n_points);
        for (int i = 0; i < n_points; ++i) {
            init_pos[4*i + 0] = loc_arr[3*i + 0] * cosf(loc_arr[3*i + 1]);
            init_pos[4*i + 1] = loc_arr[3*i + 0] * sinf(loc_arr[3*i + 1]);
            init_pos[4*i + 2] = loc_arr[3*i + 2];
            init_pos[4*i + 3] = vpar_arr[i];
        }

        size_t n = (size_t)n_points;
        int nblocks = n_points / PARTICLES_PER_BLOCK + 1;
        vector<float> minus_one(n, -1.0f);

        id<MTLBuffer> quad_b = table_buffer(ctx.device, quad_pts, params);
        id<MTLBuffer> state_b = make_buffer(ctx.device, 4*n*sizeof(float),
                                            init_pos.data(), "the particle state");
        id<MTLBuffer> t_b = make_buffer(ctx.device, n*sizeof(float), nullptr, "t");
        id<MTLBuffer> out_b = make_buffer(ctx.device, 4*n*sizeof(float), nullptr,
                                          "the derivative output");
        id<MTLBuffer> derivs_b = make_buffer(
            ctx.device,
            (size_t)nblocks*PARTICLES_PER_BLOCK*7*N_DERIV_OUTPUTS*sizeof(float),
            nullptr, "the derivative scratch space");
        id<MTLBuffer> mu_b = make_buffer(ctx.device, n*sizeof(float),
                                         minus_one.data(), "mu");
        id<MTLBuffer> dt_b = make_buffer(ctx.device, n*sizeof(float),
                                         minus_one.data(), "dt");
        id<MTLBuffer> dtmax_b = make_buffer(ctx.device, n*sizeof(float), nullptr,
                                            "dtmax");
        id<MTLBuffer> waves_b = make_buffer(ctx.device, waves.size()*sizeof(float),
                                            waves.data(), "the waves");
        if (time != nullptr) {
            memcpy(t_b.contents, time, n*sizeof(float));
        } else {
            memset(t_b.contents, 0, n*sizeof(float));
        }

        run_command(ctx.queue, ctx.setup,
                    @[state_b, quad_b, mu_b, dt_b, dtmax_b, t_b, derivs_b], params, 7,
                    nblocks);
        // waves at index 8, after the parameters at 7 (see trace_on_gpu)
        run_command(ctx.queue, ctx.test_derivs,
                    @[quad_b, state_b, t_b, out_b, derivs_b, mu_b, dt_b, waves_b,
                      waves_b],
                    params, 7, nblocks);

        return py::array_t<float>(4*n, (const float*)out_b.contents);
    }
}


template <>
py::array_t<float> test_derivatives_boozer<float>(py::array_t<float> quad_pts,
                                                  py::array_t<double> x1_range,
                                                  py::array_t<double> x2_range,
                                                  py::array_t<double> x3_range,
                                                  py::array_t<float> loc,
                                                  py::array_t<float> vpar,
                                                  double v_total, double m, double q,
                                                  double psi0, int n_points,
                                                  bool vacuum) {
    TraceParams params =
        make_params(array_ptr(x1_range), array_ptr(x2_range), array_ptr(x3_range), m,
                    q, v_total, n_points, vacuum ? RHS_BOOZER_VACUUM : RHS_BOOZER);
    set_flux(params, psi0, q);
    return derivatives_on_gpu(quad_pts, params, loc, vpar, n_points);
}

template <>
py::array_t<float> test_derivatives_cartesian<float>(py::array_t<float> quad_pts,
                                                    py::array_t<double> x1_range,
                                                    py::array_t<double> x2_range,
                                                    py::array_t<double> x3_range,
                                                    py::array_t<float> loc,
                                                    py::array_t<float> vpar,
                                                    double v_total, double m,
                                                    double q, int n_points) {
    TraceParams params =
        make_params(array_ptr(x1_range), array_ptr(x2_range), array_ptr(x3_range), m,
                    q, v_total, n_points, RHS_CARTESIAN_VACUUM);
    return derivatives_on_gpu(quad_pts, params, loc, vpar, n_points);
}

template <>
py::array_t<double> test_derivatives_cartesian<double>(py::array_t<double>,
                                                      py::array_t<double>,
                                                      py::array_t<double>,
                                                      py::array_t<double>,
                                                      py::array_t<double>,
                                                      py::array_t<double>, double,
                                                      double, double, int) {
    throw_no_fp64("test_derivatives_cartesian");
}

template <>
py::array_t<double> test_derivatives_boozer<double>(py::array_t<double>,
                                                    py::array_t<double>,
                                                    py::array_t<double>,
                                                    py::array_t<double>,
                                                    py::array_t<double>,
                                                    py::array_t<double>, double,
                                                    double, double, double, int,
                                                    bool) {
    throw_no_fp64("test_derivatives_boozer");
}

// Shared by test_derivatives_saw and test_derivatives_saw_nok: the SAW RHS at
// given points and times, mu from v_total as the CUDA test kernels compute it.
static py::array_t<float> saw_derivatives(
    const char* name, int rhs_id, py::array_t<float>& quad_pts,
    py::array_t<double>& x1_range, py::array_t<double>& x2_range,
    py::array_t<double>& x3_range, double saw_omega, py::array_t<double>& saw_srange,
    py::array_t<int>& saw_m, py::array_t<int>& saw_n, py::array_t<float>& saw_phihats,
    int saw_nharmonics, py::array_t<float>& loc, py::array_t<float>& vpar,
    py::array_t<float>& time, double v_total, double m, double q, double psi0,
    int n_points) {
    if (time.size() < n_points) {
        throw std::runtime_error(std::string(name) + ": time needs one entry per point");
    }
    TraceParams params = make_params(array_ptr(x1_range), array_ptr(x2_range),
                                     array_ptr(x3_range), m, q, v_total, n_points,
                                     rhs_id);
    set_flux(params, psi0, q);
    params.inv_psi0 = (float)(1.0 / psi0);
    vector<float> waves = pack_waves(params, name, saw_omega, saw_srange, saw_m, saw_n,
                                     saw_phihats, saw_nharmonics);
    return derivatives_on_gpu(quad_pts, params, loc, vpar, n_points, array_ptr(time),
                              waves);
}

template <>
py::array_t<float> test_derivatives_saw<float>(
    py::array_t<float> quad_pts, py::array_t<double> x1_range,
    py::array_t<double> x2_range, py::array_t<double> x3_range, double saw_omega,
    py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n,
    py::array_t<float> saw_phihats, int saw_nharmonics, py::array_t<float> loc,
    py::array_t<float> vpar, py::array_t<float> time, double v_total, double m, double q,
    double psi0, int n_points) {
    return saw_derivatives("test_derivatives_saw", RHS_BOOZER_VACUUM_SAW, quad_pts,
                           x1_range, x2_range, x3_range, saw_omega, saw_srange, saw_m,
                           saw_n, saw_phihats, saw_nharmonics, loc, vpar, time, v_total,
                           m, q, psi0, n_points);
}

template <>
py::array_t<float> test_derivatives_saw_nok<float>(
    py::array_t<float> quad_pts, py::array_t<double> x1_range,
    py::array_t<double> x2_range, py::array_t<double> x3_range, double saw_omega,
    py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n,
    py::array_t<float> saw_phihats, int saw_nharmonics, py::array_t<float> loc,
    py::array_t<float> vpar, py::array_t<float> time, double v_total, double m, double q,
    double psi0, int n_points) {
    return saw_derivatives("test_derivatives_saw_nok", RHS_BOOZER_NOK_SAW, quad_pts,
                           x1_range, x2_range, x3_range, saw_omega, saw_srange, saw_m,
                           saw_n, saw_phihats, saw_nharmonics, loc, vpar, time, v_total,
                           m, q, psi0, n_points);
}

template <>
py::array_t<double> test_derivatives_saw<double>(
    py::array_t<double>, py::array_t<double>, py::array_t<double>, py::array_t<double>,
    double, py::array_t<double>, py::array_t<int>, py::array_t<int>, py::array_t<double>,
    int, py::array_t<double>, py::array_t<double>, py::array_t<double>, double, double,
    double, double, int) {
    throw_no_fp64("test_derivatives_saw");
}

template <>
py::array_t<double> test_derivatives_saw_nok<double>(
    py::array_t<double>, py::array_t<double>, py::array_t<double>, py::array_t<double>,
    double, py::array_t<double>, py::array_t<int>, py::array_t<int>, py::array_t<double>,
    int, py::array_t<double>, py::array_t<double>, py::array_t<double>, double, double,
    double, double, int) {
    throw_no_fp64("test_derivatives_saw_nok");
}
