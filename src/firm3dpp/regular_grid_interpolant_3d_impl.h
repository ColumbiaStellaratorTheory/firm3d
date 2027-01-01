#include "regular_grid_interpolant_3d.h"
#include <xtensor/xarray.hpp>
#include "xtensor/xlayout.hpp"
#define _USE_MATH_DEFINES
#include <math.h>
#include <boost/format.hpp>
#include <iostream>
#include <iomanip>
#ifdef USE_MPI
#include <mpi.h>
#include <cstdio>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/syscall.h>
#endif
#endif

#define _EPS_ 1e-13

template<class Array>
const int RegularGridInterpolant3D<Array>::MAX_NODES;

// Copy the dof-ordered vals array into per-cell contiguous blocks
// (local_vals_flat + cell_offsets), which is the storage evaluate_local()
// reads. vals is freed afterwards; get_interpolant_data() reconstructs it
// on demand via reconstruct_vals().
template<class Array>
void RegularGridInterpolant3D<Array>::build_local_vals() {
    build_cell_offsets();
    shared_vals_flat.reset();
    local_vals_flat.assign((size_t)cells_to_keep * local_vals_size, 0.);
    fill_local_vals(local_vals_flat.data());
    Vec().swap(vals);
}

// Kept cells take consecutive blocks, in cell order.
template<class Array>
void RegularGridInterpolant3D<Array>::build_cell_offsets() {
    cell_offsets.assign((size_t)nx*ny*nz, -1);
    int64_t flat_offset = 0;
    for (size_t meshidx = 0; meshidx < cell_offsets.size(); ++meshidx) {
        if(skip_cell[meshidx])
            continue;
        cell_offsets[meshidx] = flat_offset;
        flat_offset += local_vals_size;
    }
}

template<class Array>
void RegularGridInterpolant3D<Array>::fill_local_vals(double* dest) const {
    int degree = rule.degree;
    for (int xidx = 0; xidx < nx; ++xidx) {
        for (int yidx = 0; yidx < ny; ++yidx) {
            for (int zidx = 0; zidx < nz; ++zidx) {
                int64_t flat_offset = cell_offsets[idx_cell(xidx, yidx, zidx)];
                if(flat_offset < 0)
                    continue;
                double* local_vals = dest + flat_offset;
                for (int i = 0; i < degree+1; ++i) {
                    for (int j = 0; j < degree+1; ++j) {
                        for (int k = 0; k < degree+1; ++k) {
                            size_t offset = (size_t)value_size*full_to_reduced_map[idx_dof(xidx*degree+i, yidx*degree+j, zidx*degree+k)];
                            int offset_local = value_size * idx_dof_local(i, j, k);
                            for (int l = 0; l < value_size; ++l) {
                                local_vals[offset_local + l] = vals[offset + l];
                            }
                        }
                    }
                }
            }
        }
    }
}

#ifdef USE_MPI
// Reserve a shared memory object's size; on Linux also its pages, so that a
// full /dev/shm fails here rather than as a SIGBUS on the first write.
static inline bool reserve_shared(int fd, size_t bytes) {
    if (ftruncate(fd, (off_t)bytes) != 0)
        return false;
#ifdef __linux__
    if (posix_fallocate(fd, 0, (off_t)bytes) != 0)
        return false;
#endif
    return true;
}

// The memory domain (NUMA node) this process is running in: 0 where the
// system has one domain or does not say. A rank that is not bound to cores
// may move to another domain later; it then reads its table from further
// away, no more.
static inline int memory_domain() {
#ifdef __linux__
    unsigned cpu = 0, domain = 0;
    if (syscall(SYS_getcpu, &cpu, &domain, nullptr) == 0)
        return (int)domain;
#endif
    return 0;
}

// As build_local_vals(), but the per-cell blocks are written once per memory
// domain of each node, into POSIX shared memory that every rank of the
// domain maps read-only: identical on all ranks after interpolate_batch()'s
// Allgatherv, they would otherwise take a copy per rank (~0.5 GB for a
// Boozer field's modB and its derivatives at 64^3, degree 3). The ranks of a
// node share by domain, not all together, because the system places a block
// in the domain of the rank that fills it: one block for a node of several
// domains would have most ranks read every value from another domain, which
// slows tracing. domain is this rank's domain, or negative for the one it is
// running in. Collective over comm. The object is unlinked as soon as every
// rank that shares it has mapped it, before it is filled, so nothing
// outlives the processes, and each rank unmaps it on its own when its
// interpolant goes, which needs no collective. Returns false, leaving vals
// for build_local_vals(), when the rank is alone in its domain or any rank
// of the domain cannot have the memory.
template<class Array>
bool RegularGridInterpolant3D<Array>::build_local_vals_shared(MPI_Comm comm, int domain) {
    // group: the ranks of this rank's node that are in its memory domain
    MPI_Comm node, group;
    MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
    MPI_Comm_split(node, domain < 0 ? memory_domain() : domain, 0, &group);
    MPI_Comm_free(&node);
    int group_rank, group_size;
    MPI_Comm_rank(group, &group_rank);
    MPI_Comm_size(group, &group_size);
    size_t bytes = (size_t)cells_to_keep * local_vals_size * sizeof(double);
    if (group_size == 1 || bytes == 0) {
        MPI_Comm_free(&group);
        return false;
    }
    build_cell_offsets();

    // macOS allows names of up to 31 characters
    static int instance = 0;
    char name[32] = {0};
    void* block = MAP_FAILED;
    if (group_rank == 0) {
        snprintf(name, sizeof(name), "/firm3d.%d.%d", (int)getpid(), instance++);
        int fd = shm_open(name, O_CREAT | O_EXCL | O_RDWR, 0600);
        if (fd >= 0) {
            if (reserve_shared(fd, bytes))
                block = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            close(fd);
            if (block == MAP_FAILED)
                shm_unlink(name);
        }
        if (block == MAP_FAILED)
            name[0] = 0;
    }
    // The group's other ranks map the block by its name, which its rank 0
    // then removes before filling the block: a job killed during the fill,
    // the long part, leaves no shared-memory object behind. An empty name
    // tells them that the block could not be had.
    MPI_Bcast(name, sizeof(name), MPI_CHAR, 0, group);
    if (name[0] == 0) {
        MPI_Comm_free(&group);
        return false;
    }
    if (group_rank != 0) {
        int fd = shm_open(name, O_RDONLY, 0);
        if (fd >= 0) {
            block = mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
            close(fd);
        }
    }
    int mapped = block != MAP_FAILED, all_mapped = 0;
    MPI_Allreduce(&mapped, &all_mapped, 1, MPI_INT, MPI_MIN, group);
    if (group_rank == 0)
        shm_unlink(name);
    if (!all_mapped) {
        MPI_Comm_free(&group);
        if (block != MAP_FAILED)
            munmap(block, bytes);
        return false;
    }
    if (group_rank == 0) {
        fill_local_vals(static_cast<double*>(block));
        mprotect(block, bytes, PROT_READ);
    }
    // the other ranks read the block only once the group's rank 0 has filled it
    MPI_Barrier(group);
    MPI_Comm_free(&group);
    shared_vals_flat = std::shared_ptr<const double>(
        static_cast<const double*>(block),
        [bytes](const double* p) { munmap(const_cast<double*>(p), bytes); });
    Vec().swap(local_vals_flat);
    Vec().swap(vals);
    return true;
}
#endif

template<class Array>
Vec RegularGridInterpolant3D<Array>::reconstruct_vals() const {
    int degree = rule.degree;
    Vec v((size_t)dofs_to_keep * value_size, 0.);
    for (int xidx = 0; xidx < nx; ++xidx) {
        for (int yidx = 0; yidx < ny; ++yidx) {
            for (int zidx = 0; zidx < nz; ++zidx) {
                int64_t flat_offset = cell_offsets[idx_cell(xidx, yidx, zidx)];
                if(flat_offset < 0)
                    continue;
                const double* local_vals = cell_vals() + flat_offset;
                for (int i = 0; i < degree+1; ++i) {
                    for (int j = 0; j < degree+1; ++j) {
                        for (int k = 0; k < degree+1; ++k) {
                            size_t offset = (size_t)value_size*full_to_reduced_map[idx_dof(xidx*degree+i, yidx*degree+j, zidx*degree+k)];
                            int offset_local = value_size * idx_dof_local(i, j, k);
                            for (int l = 0; l < value_size; ++l) {
                                v[offset + l] = local_vals[offset_local + l];
                            }
                        }
                    }
                }
            }
        }
    }
    return v;
}

template<class Array>
void RegularGridInterpolant3D<Array>::interpolate_batch(std::function<Vec(Vec, Vec, Vec)> &f) {
    vals.assign((size_t)dofs_to_keep * value_size, 0.);
    int BATCH_SIZE = 16384;
    int NUM_BATCHES = dofs_to_keep/BATCH_SIZE + (dofs_to_keep % BATCH_SIZE != 0);

    for (int i = 0; i < NUM_BATCHES; ++i) {
        uint32_t first = i * BATCH_SIZE;
        uint32_t last = std::min((uint32_t)((i+1) * BATCH_SIZE), dofs_to_keep);
        Vec xsub(last-first, 0.), ysub(last-first, 0.), zsub(last-first, 0.);
        dof_coords(first, last, xsub, ysub, zsub);
        Vec fxyzsub  = f(xsub, ysub, zsub);
        for (int j = 0; j < last-first; ++j) {
            for (int l = 0; l < value_size; ++l) {
                vals[first * value_size + j * value_size + l] = fxyzsub[j * value_size + l];
            }
        }
    }
    build_local_vals();
}

#ifdef USE_MPI
template<class Array>
void RegularGridInterpolant3D<Array>::interpolate_batch(std::function<Vec(Vec, Vec, Vec)> &f, MPI_Comm comm, bool share, int domain) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    int total_dofs = dofs_to_keep;
    int base = total_dofs / size;
    int rem = total_dofs % size;
    int local_dofs = base + (rank < rem ? 1 : 0);
    int local_first = rank * base + (rank < rem ? rank : rem);
    int local_last = local_first + local_dofs;

    int BATCH_SIZE = 16384;
    Vec local_vals(local_dofs * value_size, 0.);

    for (int first = local_first; first < local_last; first += BATCH_SIZE) {
        int last = std::min(first + BATCH_SIZE, local_last);
        Vec xsub(last-first, 0.), ysub(last-first, 0.), zsub(last-first, 0.);
        dof_coords(first, last, xsub, ysub, zsub);
        Vec fxyzsub = f(xsub, ysub, zsub);

        int local_offset = (first - local_first) * value_size;
        for (int j = 0; j < last-first; ++j) {
            for (int l = 0; l < value_size; ++l) {
                local_vals[local_offset + j * value_size + l] = fxyzsub[j * value_size + l];
            }
        }
    }
    std::vector<int> recv_counts(size, 0);
    std::vector<int> recv_displs(size, 0);
    for (int r = 0; r < size; ++r) {
        int r_dofs = base + (r < rem ? 1 : 0);
        recv_counts[r] = r_dofs * value_size;
        if (r > 0) {
            recv_displs[r] = recv_displs[r - 1] + recv_counts[r - 1];
        }
    }

    vals = Vec(total_dofs * value_size, 0.);
    MPI_Allgatherv(
        local_vals.data(),
        local_dofs * value_size,
        MPI_DOUBLE,
        vals.data(),
        recv_counts.data(),
        recv_displs.data(),
        MPI_DOUBLE,
        comm
    );
    // Build the per-cell evaluation storage (same on all ranks): a copy per
    // rank, or with share one per memory domain where its ranks can share it
    if (!(share && build_local_vals_shared(comm, domain)))
        build_local_vals();
}
#endif

template<class Array>
void RegularGridInterpolant3D<Array>::evaluate_batch(Array& xyz, Array& fxyz){
    if(fxyz.layout() != xt::layout_type::row_major)
          throw std::runtime_error("fxyz needs to be in row-major storage order");
    int npoints = xyz.shape(0);
    for (int i = 0; i < npoints; ++i) {
        evaluate_inplace(xyz(i, 0), xyz(i, 1), xyz(i, 2), fxyz.data() + value_size*i);
    }
}

template<class Array>
Vec RegularGridInterpolant3D<Array>::evaluate(double x, double y, double z){
    Vec fxyz(value_size, 0.);
    evaluate_inplace(x, y, z, fxyz.data());
    return fxyz;

}

template<class Array>
void RegularGridInterpolant3D<Array>::evaluate_inplace(double x, double y, double z, double* res){

    // to avoid funny business when the data is just a tiny bit out of bounds
    // due to machine precision, we perform this check and shift
    if(x >= xmax) x -= _EPS_;
    else if (x <= xmin) x += _EPS_;
    if(y >= ymax) y -= _EPS_;
    else if (y <= ymin) y += _EPS_;
    if(z >= zmax) z -= _EPS_;
    else if (z <= zmin) z += _EPS_;

    int xidx = int(nx*(x-xmin)/(xmax-xmin)); // find idx so that xmesh[xidx] <= x <= xs[xidx+1]
    int yidx = int(ny*(y-ymin)/(ymax-ymin));
    int zidx = int(nz*(z-zmin)/(zmax-zmin));
    if(!out_of_bounds_ok){
        if(xidx < 0 || xidx >= nx)
            throw std::runtime_error((boost::format("xidx=%d not within [0, %d]") % xidx % (nx-1)).str());
        if(yidx < 0 || yidx >= ny)
            throw std::runtime_error((boost::format("yidx=%d not within [0, %d]") % yidx % (ny-1)).str());
        if(zidx < 0 || zidx >= nz)
            throw std::runtime_error((boost::format("zidx=%d not within [0, %d]") % zidx % (nz-1)).str());
    } else {
        // Clamp cell indices to match CUDA kernel convention (cuda_kernel.cu:700-704).
        xidx = std::max(0, std::min(nx-1, xidx));
        yidx = std::max(0, std::min(ny-1, yidx));
        zidx = std::max(0, std::min(nz-1, zidx));
    }
    double xlocal = (x-xmesh[xidx])/hx;
    double ylocal = (y-ymesh[yidx])/hy;
    double zlocal = (z-zmesh[zidx])/hz;
    return evaluate_local(xlocal, ylocal, zlocal, idx_cell(xidx, yidx, zidx), res);
}

// Evaluate one cell: res[l] = sum_i p_i(x) [ sum_j p_j(y) [ sum_k p_k(z)
// v[i,j,k,l] ] ], over the (degree+1)^3 dofs of the cell, whose values are
// stored contiguously (VS per dof) at vp.
template<int VS>
static inline void interp_cell_accumulate(const double* __restrict vp, const double* pkxs, const double* pkys, const double* pkzs, int degree, double* __restrict res)
{
    double sumi[VS];
    for (int l = 0; l < VS; ++l)
        sumi[l] = 0.;
    for (int i = 0; i < degree+1; ++i) {
        double sumj[VS];
        for (int l = 0; l < VS; ++l)
            sumj[l] = 0.;
        for (int j = 0; j < degree+1; ++j) {
            double sumk[VS];
            for (int l = 0; l < VS; ++l)
                sumk[l] = 0.;
            for (int k = 0; k < degree+1; ++k) {
                double pkz = pkzs[k];
                for (int l = 0; l < VS; ++l)
                    sumk[l] += vp[l] * pkz;
                vp += VS;
            }
            double pjy = pkys[j];
            for (int l = 0; l < VS; ++l)
                sumj[l] += sumk[l] * pjy;
        }
        double pix = pkxs[i];
        for (int l = 0; l < VS; ++l)
            sumi[l] += sumj[l] * pix;
    }
    for (int l = 0; l < VS; ++l)
        res[l] = sumi[l];
}

template<class Array>
void RegularGridInterpolant3D<Array>::evaluate_local(double x, double y, double z, int cell_idx, double* res)
{
    int degree = rule.degree;
    int64_t flat_offset = cell_offsets[cell_idx];
    if (flat_offset < 0) {
        if(out_of_bounds_ok)
            return;
        else
            throw std::runtime_error((boost::format("cell_idx=%d is outside the interpolation domain") % cell_idx).str());
    }

    double pkxs[MAX_NODES], pkys[MAX_NODES], pkzs[MAX_NODES];
    if(xsimd::simd_type<double>::size >= 3){
        simd_t xyz;
        xyz[0] = x;
        xyz[1] = y;
        xyz[2] = z;
        for (int k = 0; k < degree+1; ++k) {
            simd_t temp = this->rule.basis_fun(k, xyz);
            pkxs[k] = temp[0];
            pkys[k] = temp[1];
            pkzs[k] = temp[2];
        }
    } else {
        for (int k = 0; k < degree+1; ++k) {
            pkxs[k] = this->rule.basis_fun(k, x);
            pkys[k] = this->rule.basis_fun(k, y);
            pkzs[k] = this->rule.basis_fun(k, z);
        }
    }

    const double* val_ptr = cell_vals() + flat_offset;
    switch (value_size) {
        // dispatch the common small sizes to compile-time kernels
        case 1: interp_cell_accumulate<1>(val_ptr, pkxs, pkys, pkzs, degree, res); return;
        case 2: interp_cell_accumulate<2>(val_ptr, pkxs, pkys, pkzs, degree, res); return;
        case 3: interp_cell_accumulate<3>(val_ptr, pkxs, pkys, pkzs, degree, res); return;
        case 4: interp_cell_accumulate<4>(val_ptr, pkxs, pkys, pkzs, degree, res); return;
    }
    // general case (value_size > 4): same nesting as above, with scratch
    // sized at runtime. The scratch vectors allocate on every call, which is
    // acceptable because no field interpolant takes this path: everything in
    // boozermagneticfield_interpolated.h has value_size <= 3.
    const double* __restrict vp = val_ptr;
    double* __restrict out = res;
    std::vector<double> sumj(value_size), sumk(value_size);
    for (int l = 0; l < value_size; ++l) {
        out[l] = 0.;
    }
    for (int i = 0; i < degree+1; ++i) {
        std::fill(sumj.begin(), sumj.end(), 0.);
        for (int j = 0; j < degree+1; ++j) {
            std::fill(sumk.begin(), sumk.end(), 0.);
            for (int k = 0; k < degree+1; ++k) {
                double pkz = pkzs[k];
                for (int l = 0; l < value_size; ++l) {
                    sumk[l] += vp[l] * pkz;
                }
                vp += value_size;
            }
            double pjy = pkys[j];
            for (int l = 0; l < value_size; ++l) {
                sumj[l] += sumk[l] * pjy;
            }
        }
        double pix = pkxs[i];
        for (int l = 0; l < value_size; ++l) {
            out[l] += sumj[l] * pix;
        }
    }
}

template<class Array>
std::pair<double, double> RegularGridInterpolant3D<Array>::estimate_error(std::function<Vec(Vec, Vec, Vec)> &f, int samples) {
    std::default_random_engine generator;
    std::uniform_real_distribution<double> distribution(0.0, +1.0);
    double err = 0;
    double errsq = 0;
    Vec xs(samples, 0.);
    Vec ys(samples, 0.);
    Vec zs(samples, 0.);
    Array xyz = xt::zeros<double>({samples, 3});
    Array fhxyz = xt::zeros<double>({samples, value_size});
    for (int i = 0; i < samples; ++i) {
        xs[i] = xmin + distribution(generator)*(xmax-xmin);
        ys[i] = ymin + distribution(generator)*(ymax-ymin);
        zs[i] = zmin + distribution(generator)*(zmax-zmin);
        xyz(i, 0) = xs[i];
        xyz(i, 1) = ys[i];
        xyz(i, 2) = zs[i];
    }
    Vec fx = f(xs, ys, zs);
    this->evaluate_batch(xyz, fhxyz);
    for (int i = 0; i < samples; ++i) {
        double diff = 0.;
        for (int l = 0; l < value_size; ++l) {
            diff += std::pow(fx[value_size*i+l]-fhxyz(i, l), 2);
        }
        diff = std::sqrt(diff);
        err += diff;
        errsq += diff*diff;
    }
    double mean = err/samples;
    double std = std::sqrt((errsq - err*err/samples)/(samples-1)/samples);
    return std::make_pair(mean-std, mean+std);
}



Vec linspace(double min, double max, int n, bool endpoint) {
    Vec res(n, 0.);
    if(endpoint) {
        double h = (max-min)/(n-1);
        for (int i = 0; i < n; ++i)
            res[i] = min + i*h;
    } else {
        double h = (max-min)/n;
        for (int i = 0; i < n; ++i)
            res[i] = min + i*h;
    }
    return res;
}

template<class Array>
std::map<std::string, std::vector<double>> RegularGridInterpolant3D<Array>::get_interpolant_data() const {
    std::map<std::string, std::vector<double>> data;
    data["vals"] = reconstruct_vals();
    data["nx"] = {static_cast<double>(nx)};
    data["ny"] = {static_cast<double>(ny)};
    data["nz"] = {static_cast<double>(nz)};
    data["hx"] = {hx};
    data["hy"] = {hy};
    data["hz"] = {hz};
    data["xmin"] = {xmin};
    data["ymin"] = {ymin};
    data["zmin"] = {zmin};
    data["xmax"] = {xmax};
    data["ymax"] = {ymax};
    data["zmax"] = {zmax};
    data["value_size"] = {static_cast<double>(value_size)};
    data["degree"] = {static_cast<double>(rule.degree)};
    return data;
}

template<class Array>
void RegularGridInterpolant3D<Array>::set_interpolant_data(const std::map<std::string, std::vector<double>>& data) {
    // Look up "vals" in the map. find() returns an iterator pointing to a
    // std::pair<key, value>. Access the value via .second (key is .first).
    auto it = data.find("vals");
    if (it == data.end())
        throw std::runtime_error("set_interpolant_data: no 'vals' entry in data");
    if (it->second.size() != (size_t)dofs_to_keep * value_size)
        throw std::runtime_error((boost::format("set_interpolant_data: 'vals' has size %d but this grid needs %d") % it->second.size() % ((size_t)dofs_to_keep * value_size)).str());
    vals = it->second;

    // Rebuild the cell-indexed evaluation storage from vals - same
    // construction as interpolate_batch() but without calling the function
    // to compute values.
    build_local_vals();
}
