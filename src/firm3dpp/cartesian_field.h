#pragma once

// A coil field interpolated in cylindrical coordinates, the guiding-centre
// equations in Cartesian coordinates that trace particles in it, and the
// stopping criterion that ends a trace on leaving the plasma, for collisional
// tracing on the CPU (particle_guiding_center_cartesian_collision_tracing).
//
// Ported from simsopt (https://github.com/hiddenSymmetries/simsopt), so that
// with collisions off this tracer follows simsopt's guiding-centre tracer
// (simsopt.field.trace_particles, mode "gc_vac") to rounding wherever the
// field's and the levelset's interpolation grids hold the point. Off them the
// two differ: firm3d's interpolant extrapolates from the nearest cell, as the
// CUDA and Metal kernels clamp to it, where simsopt's (1.11.1) leaves its
// output untouched or reads a neighbouring cell. The stages of a step that
// leaves the plasma reach off the field's grid, which ends at the boundary.
// Ported:
// - CartesianCollisionField::evaluate follows InterpolatedField in
//   src/simsoptpp/magneticfield_interpolated.h (the symmetry maps and the
//   cylindrical-to-Cartesian rotation) and MagneticField in
//   src/simsoptpp/magneticfield.h (set_points_cyl, |B|);
// - GuidingCenterVacuumCartesianRHS is GuidingCenterVacuumRHS in
//   src/simsoptpp/tracing.cpp, with mu settable for the collision kick;
// - LevelsetStoppingCriterion is the class of that name in
//   src/simsoptpp/tracing.h.
//
// simsopt is distributed under the MIT License, reproduced from its LICENSE:
//
// Copyright (c) 2023 Simsopt contributors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

#include "xtensor-python/pytensor.hpp"
#include "regular_grid_interpolant_3d.h"
#include "tracing.h"
#include "tracing_helpers.h"

using std::shared_ptr;
using std::vector;

using InterpolantArray = xt::pytensor<double, 2, xt::layout_type::row_major>;
using CylindricalInterpolant = RegularGridInterpolant3D<InterpolantArray>;

// The field a Cartesian collisional trace runs in: B and grad|B| in
// cylindrical components, and the flux label the kick reads the background
// profiles at (null for collisionless tracing), each interpolated on the
// same (r, phi, z) grid, which covers
// one field period above the midplane when the field has stellarator
// symmetry, as simsopt's InterpolatedField does. It keeps its last point's
// evaluation, which a step's kick and the solver's restart after it ask for
// again (the step's last stage evaluated the accepted point), so it is not
// reentrant: one trace at a time per object.
class CartesianCollisionField {
public:
    CartesianCollisionField(shared_ptr<CylindricalInterpolant> B_cyl,
                            shared_ptr<CylindricalInterpolant> GradAbsB_cyl,
                            shared_ptr<CylindricalInterpolant> flux_label, int nfp,
                            bool stellsym)
        : B_cyl_(B_cyl), GradAbsB_cyl_(GradAbsB_cyl), flux_label_(flux_label),
          nfp_(nfp), stellsym_(stellsym), point_(xt::zeros<double>({1, 3})),
          vec_(xt::zeros<double>({1, 3})), scalar_(xt::zeros<double>({1, 1})) {
        if (nfp < 1) {
            throw std::invalid_argument("CartesianCollisionField: nfp must be >= 1");
        }
    }

    // B and grad|B| in Cartesian components, and |B|, at (x, y, z).
    void evaluate(double x, double y, double z, double B[3], double GradAbsB[3],
                  double& AbsB) {
        if (x == field_xyz_[0] && y == field_xyz_[1] && z == field_xyz_[2]) {
            std::copy(field_B_, field_B_ + 3, B);
            std::copy(field_G_, field_G_ + 3, GradAbsB);
            AbsB = field_AbsB_;
            return;
        }
        double r, phi;
        bool mirrored;
        to_grid(x, y, z, r, phi, mirrored);
        double B_cyl[3], G_cyl[3];
        interpolate(*B_cyl_, vec_, B_cyl, 3);
        interpolate(*GradAbsB_cyl_, vec_, G_cyl, 3);
        if (mirrored) {
            B_cyl[0] = -B_cyl[0];
            G_cyl[1] = -G_cyl[1];
            G_cyl[2] = -G_cyl[2];
        }
        const double c = std::cos(phi), s = std::sin(phi);
        B[0] = c * B_cyl[0] - s * B_cyl[1];
        B[1] = s * B_cyl[0] + c * B_cyl[1];
        B[2] = B_cyl[2];
        GradAbsB[0] = c * G_cyl[0] - s * G_cyl[1];
        GradAbsB[1] = s * G_cyl[0] + c * G_cyl[1];
        GradAbsB[2] = G_cyl[2];
        AbsB = std::sqrt(B[0] * B[0] + B[1] * B[1] + B[2] * B[2]);
        field_xyz_[0] = x;
        field_xyz_[1] = y;
        field_xyz_[2] = z;
        std::copy(B, B + 3, field_B_);
        std::copy(GradAbsB, GradAbsB + 3, field_G_);
        field_AbsB_ = AbsB;
    }

    double modB(double x, double y, double z) {
        double B[3], G[3], AbsB;
        evaluate(x, y, z, B, G, AbsB);
        return AbsB;
    }

    bool has_flux_label() const { return flux_label_ != nullptr; }

    // The flux label at (x, y, z); scalar, so unchanged by the symmetries.
    double flux_label(double x, double y, double z) {
        if (!flux_label_) {
            throw std::logic_error(
                "CartesianCollisionField: built without a flux label, which "
                "collisional tracing reads the background profiles at");
        }
        double r, phi;
        bool mirrored;
        to_grid(x, y, z, r, phi, mirrored);
        double s;
        interpolate(*flux_label_, scalar_, &s, 1);
        return s;
    }

private:
    // (r, phi) of (x, y, z) as simsopt's tracer passes them to
    // set_points_cyl (which takes phi modulo 2 pi), and into point_ the point
    // of the interpolation grid that holds the field there
    // (InterpolatedField::exploit_symmetries_points); kept for the last point.
    void to_grid(double x, double y, double z, double& r, double& phi, bool& mirrored) {
        if (x == grid_xyz_[0] && y == grid_xyz_[1] && z == grid_xyz_[2]) {
            r = grid_r_;
            phi = grid_phi_;
            mirrored = grid_mirrored_;
            return;
        }
        r = std::sqrt(x * x + y * y);
        phi = std::atan2(y, x);
        if (phi < 0) {
            phi += 2 * M_PI;
        }
        phi = std::fmod(phi, 2 * M_PI);
        const double period = (2 * M_PI) / nfp_;
        double z_sym = z, phi_sym = phi;
        mirrored = z < 0 && stellsym_;
        if (mirrored) {
            z_sym = -z;
            phi_sym = 2 * M_PI - phi;
        }
        const int phi_mult = int(phi_sym / period);
        point_(0, 0) = r;
        point_(0, 1) = phi_sym - phi_mult * period;
        point_(0, 2) = z_sym;
        grid_xyz_[0] = x;
        grid_xyz_[1] = y;
        grid_xyz_[2] = z;
        grid_r_ = r;
        grid_phi_ = phi;
        grid_mirrored_ = mirrored;
    }

    // An interpolant's values at point_, through its public batch evaluation
    // (as InterpolatedField evaluates its own), into out.
    void interpolate(CylindricalInterpolant& interpolant, InterpolantArray& values,
                     double* out, int n) {
        interpolant.evaluate_batch(point_, values);
        for (int i = 0; i < n; ++i) {
            out[i] = values(0, i);
        }
    }

    shared_ptr<CylindricalInterpolant> B_cyl_, GradAbsB_cyl_, flux_label_;
    int nfp_;
    bool stellsym_;
    // scratch for one point's evaluation: the grid point, and the values
    InterpolantArray point_, vec_, scalar_;
    // the last point mapped to the grid (point_ holds it) and the last
    // evaluated, with its field; NaN, which equals nothing, until then
    double grid_xyz_[3] = {NAN, NAN, NAN}, grid_r_ = 0, grid_phi_ = 0;
    bool grid_mirrored_ = false;
    double field_xyz_[3] = {NAN, NAN, NAN}, field_B_[3] = {}, field_G_[3] = {},
           field_AbsB_ = 0;
};

// Guiding-centre equations of a vacuum field in Cartesian coordinates, state
// (x, y, z, v_par); simsopt's GuidingCenterVacuumRHS:
//   d(x, y, z)/dt = v_par B / |B| + m / (q |B|^3) (v_perp^2 / 2 + v_par^2) B x grad|B|
//   dv_par/dt     = -mu B . grad|B| / |B|
// with v_perp^2 = 2 mu |B|, mu settable so that the collision kick can
// change it between steps.
class GuidingCenterVacuumCartesianRHS : public BaseRHS {
public:
    GuidingCenterVacuumCartesianRHS(shared_ptr<CartesianCollisionField> field, double m,
                                    double q, double mu)
        : field_(field), m_(m), q_(q), mu_(mu) {}

    void operator()(const vector<double>& ys, vector<double>& dydt, double) override {
        const double v_par = ys[3];
        double B[3], GradAbsB[3], AbsB;
        field_->evaluate(ys[0], ys[1], ys[2], B, GradAbsB, AbsB);
        const double BcrossGradAbsB[3] = {
            (B[1] * GradAbsB[2]) - (B[2] * GradAbsB[1]),
            (B[2] * GradAbsB[0]) - (B[0] * GradAbsB[2]),
            (B[0] * GradAbsB[1]) - (B[1] * GradAbsB[0]),
        };
        const double v_perp2 = 2 * mu_ * AbsB;
        const double fak1 = (v_par / AbsB);
        const double fak2 = (m_ / (q_ * std::pow(AbsB, 3))) * (0.5 * v_perp2 + v_par * v_par);
        dydt[0] = fak1 * B[0] + fak2 * BcrossGradAbsB[0];
        dydt[1] = fak1 * B[1] + fak2 * BcrossGradAbsB[1];
        dydt[2] = fak1 * B[2] + fak2 * BcrossGradAbsB[2];
        dydt[3] = -mu_ * (B[0] * GradAbsB[0] + B[1] * GradAbsB[1] + B[2] * GradAbsB[2]) / AbsB;
    }

    int get_state_size() const override { return 4; }

    void set_mu(double mu) override { mu_ = mu; }

private:
    shared_ptr<CartesianCollisionField> field_;
    double m_, q_, mu_;
};

// Stops a trace where a signed distance to the plasma boundary, interpolated
// over the full torus in (r, phi, z), is negative: outside the boundary.
// Called with Cartesian (x, y, z) in the coordinate slots; simsopt's
// LevelsetStoppingCriterion, which the benchmarks' CPU Cartesian legs use
// with a SurfaceClassifier's interpolant. Off that interpolant's grid (0.1 m
// beyond the boundary) firm3d's extrapolates the distance from the nearest
// cell, so a step ending there counts as lost; simsopt's (1.11.1) may leave
// its output at 0 there, which does not stop the trace.
class LevelsetStoppingCriterion : public StoppingCriterion {
public:
    explicit LevelsetStoppingCriterion(shared_ptr<CylindricalInterpolant> levelset)
        : levelset_(levelset) {}

    bool operator()(int, double, double, double x, double y, double z,
                    double = 0) override {
        const double r = std::sqrt(x * x + y * y);
        double phi = std::atan2(y, x);
        if (phi < 0) {
            phi += 2 * M_PI;
        }
        return levelset_->evaluate(r, phi, z)[0] < 0;
    }

private:
    shared_ptr<CylindricalInterpolant> levelset_;
};
