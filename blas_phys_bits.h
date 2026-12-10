#ifndef CARP_BLAS_PHYS_BITS_H
#define CARP_BLAS_PHYS_BITS_H

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define CBPHYS_FOLD_BIT     0x80000000u
#define CBPHYS_LEAF_BIT     0x40000000u
#define CBPHYS_FOLD_LIQ_BIT 0x01000000u
#define CBPHYS_PAYLOAD30    0x3FFFFFFFu

/* 4x4x4 Brick Face & Bitplane Masks (`bit = x | (y << 2) | (z << 4)`) */
#define CBPHYS_FACE_NX 0x1111111111111111ULL
#define CBPHYS_FACE_PX 0x8888888888888888ULL
#define CBPHYS_FACE_NY 0x000F000F000F000FULL
#define CBPHYS_FACE_PY 0xF000F000F000F000ULL
#define CBPHYS_FACE_NZ 0x000000000000FFFFULL
#define CBPHYS_FACE_PZ 0xFFFF000000000000ULL

#define CBPHYS_X1 0x2222222222222222ULL
#define CBPHYS_X2 0x4444444444444444ULL
#define CBPHYS_X3 0x8888888888888888ULL

#define CBPHYS_Y1 0x00F000F000F000F0ULL
#define CBPHYS_Y2 0x0F000F000F000F00ULL
#define CBPHYS_Y3 0xF000F000F000F000ULL

#define CBPHYS_Z1 0x00000000FFFF0000ULL
#define CBPHYS_Z2 0x0000FFFF00000000ULL
#define CBPHYS_Z3 0xFFFF000000000000ULL

typedef struct {
    int64_t n;
    double  sx, sy, sz;
    double  sxx, syy, szz;
    double  sxy, syz, szx;
} CbphysMoments;

static inline uint64_t cbphys_pack64(uint32_t lo, uint32_t hi) {
    return ((uint64_t)hi << 32) | (uint64_t)lo;
}

static inline uint64_t cbphys_dilate64(uint64_t s, uint64_t valid) {
    uint64_t n = s
               | ((s & ~CBPHYS_FACE_PX) << 1)
               | ((s & ~CBPHYS_FACE_NX) >> 1)
               | ((s & ~CBPHYS_FACE_PY) << 4)
               | ((s & ~CBPHYS_FACE_NY) >> 4)
               | ((s & ~CBPHYS_FACE_PZ) << 16)
               | ((s & ~CBPHYS_FACE_NZ) >> 16);
    return n & valid;
}

/* ============================================================================
 * 1. Loop-Free 64-Bit Bitplane `POPCNT` + `FOLD_BIT` Solid-Cube Inertia Tensor
 * ============================================================================ */
static inline void cbphys_accum_bitplane64(CbphysMoments* M, uint64_t m, double x0, double y0, double z0) {
    if (m == 0ULL) return;
    int n = __builtin_popcountll(m);
    double fn = (double)n;

    int cx1 = __builtin_popcountll(m & CBPHYS_X1), cx2 = __builtin_popcountll(m & CBPHYS_X2), cx3 = __builtin_popcountll(m & CBPHYS_X3);
    int cy1 = __builtin_popcountll(m & CBPHYS_Y1), cy2 = __builtin_popcountll(m & CBPHYS_Y2), cy3 = __builtin_popcountll(m & CBPHYS_Y3);
    int cz1 = __builtin_popcountll(m & CBPHYS_Z1), cz2 = __builtin_popcountll(m & CBPHYS_Z2), cz3 = __builtin_popcountll(m & CBPHYS_Z3);

    double lx  = (double)(cx1 + 2*cx2 + 3*cx3);
    double ly  = (double)(cy1 + 2*cy2 + 3*cy3);
    double lz  = (double)(cz1 + 2*cz2 + 3*cz3);
    double lxx = (double)(cx1 + 4*cx2 + 9*cx3);
    double lyy = (double)(cy1 + 4*cy2 + 9*cy3);
    double lzz = (double)(cz1 + 4*cz2 + 9*cz3);

    static const uint64_t XM[3] = {CBPHYS_X1, CBPHYS_X2, CBPHYS_X3};
    static const uint64_t YM[3] = {CBPHYS_Y1, CBPHYS_Y2, CBPHYS_Y3};
    static const uint64_t ZM[3] = {CBPHYS_Z1, CBPHYS_Z2, CBPHYS_Z3};
    int ixy = 0, iyz = 0, izx = 0;
    for (int a = 0; a < 3; a++) {
        for (int b = 0; b < 3; b++) {
            int w = (a + 1) * (b + 1);
            ixy += w * __builtin_popcountll(m & XM[a] & YM[b]);
            iyz += w * __builtin_popcountll(m & YM[a] & ZM[b]);
            izx += w * __builtin_popcountll(m & ZM[a] & XM[b]);
        }
    }

    M->n   += n;
    M->sx  += fn * x0 + lx;
    M->sy  += fn * y0 + ly;
    M->sz  += fn * z0 + lz;
    M->sxx += fn * x0 * x0 + 2.0 * x0 * lx + lxx;
    M->syy += fn * y0 * y0 + 2.0 * y0 * ly + lyy;
    M->szz += fn * z0 * z0 + 2.0 * z0 * lz + lzz;
    M->sxy += fn * x0 * y0 + x0 * ly + y0 * lx + (double)ixy;
    M->syz += fn * y0 * z0 + y0 * lz + z0 * ly + (double)iyz;
    M->szx += fn * z0 * x0 + z0 * lx + x0 * lz + (double)izx;
}

static inline void cbphys_accum_solid_cube(CbphysMoments* M, double x0, double y0, double z0, int W) {
    double w   = (double)W;
    double w2  = w * w;
    double sk  = 0.5 * w * (w - 1.0);
    double sk2 = ((w - 1.0) * w * (2.0 * w - 1.0)) / 6.0;
    double sx1 = w * x0 + sk, sy1 = w * y0 + sk, sz1 = w * z0 + sk;

    M->n   += (int64_t)W * (int64_t)W * (int64_t)W;
    M->sx  += w2 * sx1;
    M->sy  += w2 * sy1;
    M->sz  += w2 * sz1;
    M->sxx += w2 * (w * x0 * x0 + 2.0 * x0 * sk + sk2);
    M->syy += w2 * (w * y0 * y0 + 2.0 * y0 * sk + sk2);
    M->szz += w2 * (w * z0 * z0 + 2.0 * z0 * sk + sk2);
    M->sxy += w * sx1 * sy1;
    M->syz += w * sy1 * sz1;
    M->szx += w * sz1 * sx1;
}

static inline void cbphys_invert_3x3(const double I[9], double inv[9]) {
    double a = I[0], b = I[1], c = I[2];
    double d = I[3], e = I[4], f = I[5];
    double g = I[6], h = I[7], k = I[8];
    double c00 =  (e*k - f*h), c01 = -(d*k - f*g), c02 =  (d*h - e*g);
    double c10 = -(b*k - c*h), c11 =  (a*k - c*g), c12 = -(a*h - b*g);
    double c20 =  (b*f - c*e), c21 = -(a*f - c*d), c22 =  (a*e - b*d);
    double det = a*c00 + b*c01 + c*c02;
    if (fabs(det) < 1.0e-30) {
        memset(inv, 0, 9 * sizeof(double));
        inv[0] = inv[4] = inv[8] = 1.0;
        return;
    }
    double id = 1.0 / det;
    inv[0] = c00 * id; inv[1] = c10 * id; inv[2] = c20 * id;
    inv[3] = c01 * id; inv[4] = c11 * id; inv[5] = c21 * id;
    inv[6] = c02 * id; inv[7] = c12 * id; inv[8] = c22 * id;
}

/* Finalize `out_d[0..21]`:
 *   [0]      = mass
 *   [1..3]   = com.x, com.y, com.z (meters relative to BLAS geometric center `[-hext..+hext]^3`)
 *   [4..12]  = I_com[0..8] (3x3 row-major)
 *   [13..21] = I_inv[0..8] (3x3 row-major) */
static inline int64_t cbphys_finalize_moments(const CbphysMoments* M, int dim, double vsize, double density, double* out_d) {
    memset(out_d, 0, 22 * sizeof(double));
    if (M->n <= 0) {
        out_d[0]  = 0.0;
        out_d[4]  = out_d[8]  = out_d[12] = 1.0;
        out_d[13] = out_d[17] = out_d[21] = 1.0;
        return 0;
    }
    double fn   = (double)M->n;
    double m0   = density * vsize * vsize * vsize;
    double mass = fn * m0;
    double hext = 0.5 * (double)dim * vsize;
    double ox   = -hext + 0.5 * vsize;
    double mx   = M->sx / fn, my = M->sy / fn, mz = M->sz / fn;

    out_d[0] = mass;
    out_d[1] = ox + mx * vsize;
    out_d[2] = ox + my * vsize;
    out_d[3] = ox + mz * vsize;

    double vxx = fmax(0.05 * fn, (M->sxx - M->sx * mx) + fn * (1.0 / 12.0));
    double vyy = fmax(0.05 * fn, (M->syy - M->sy * my) + fn * (1.0 / 12.0));
    double vzz = fmax(0.05 * fn, (M->szz - M->sz * mz) + fn * (1.0 / 12.0));
    double vxy = M->sxy - M->sx * my;
    double vyz = M->syz - M->sy * mz;
    double vzx = M->szx - M->sz * mx;

    double sc = m0 * vsize * vsize;
    double* I = &out_d[4];
    I[0] =  sc * (vyy + vzz); I[1] = -sc * vxy;         I[2] = -sc * vzx;
    I[3] = -sc * vxy;         I[4] =  sc * (vzz + vxx); I[5] = -sc * vyz;
    I[6] = -sc * vzx;         I[7] = -sc * vyz;         I[8] =  sc * (vxx + vyy);
    cbphys_invert_3x3(I, &out_d[13]);
    return M->n;
}

/* Exact mass properties of a `PyramidBlas64` (`solid_only != 0` counts only solid bricks/bits!) */
static inline int64_t cbphys_pyramid_mass_props(
    const uint32_t* dir,
    const uint32_t* hdr_words,
    int bdim,
    int solid_only,
    double vsize,
    double density,
    double* out_d
) {
    CbphysMoments M;
    memset(&M, 0, sizeof(M));
    for (int bz = 0; bz < bdim; bz++) {
        for (int by = 0; by < bdim; by++) {
            for (int bx = 0; bx < bdim; bx++) {
                uint32_t slot = dir[(bz * bdim + by) * bdim + bx];
                if (slot == 0u) continue;
                double x0 = (double)(bx * 4), y0 = (double)(by * 4), z0 = (double)(bz * 4);
                if ((slot & CBPHYS_FOLD_BIT) != 0u) {
                    if (solid_only && ((slot & CBPHYS_FOLD_LIQ_BIT) != 0u)) continue;
                    cbphys_accum_solid_cube(&M, x0, y0, z0, 4);
                } else {
                    uint32_t pid = slot & CBPHYS_PAYLOAD30;
                    uint64_t m = solid_only
                        ? cbphys_pack64(hdr_words[pid * 8u + 2u], hdr_words[pid * 8u + 3u])
                        : cbphys_pack64(hdr_words[pid * 8u + 0u], hdr_words[pid * 8u + 1u]);
                    cbphys_accum_bitplane64(&M, m, x0, y0, z0);
                }
            }
        }
    }
    return cbphys_finalize_moments(&M, bdim * 4, vsize, density, out_d);
}

static inline void cbphys_tree_moments_rec(
    const uint32_t* nw,
    uint32_t lo, uint32_t hi, uint32_t ptr,
    int level, int x0, int y0, int z0,
    CbphysMoments* M
) {
    uint64_t mask = cbphys_pack64(lo, hi);
    if (mask == 0ULL) return;
    int sub_w  = 1 << ((level - 1) * 2);
    int node_w = sub_w * 4;

    if ((ptr & CBPHYS_FOLD_BIT) != 0u) {
        if (mask == 0xFFFFFFFFFFFFFFFFULL) {
            cbphys_accum_solid_cube(M, (double)x0, (double)y0, (double)z0, node_w);
            return;
        }
        uint64_t rem = mask;
        while (rem != 0ULL) {
            int b = __builtin_ctzll(rem);
            cbphys_accum_solid_cube(M, (double)(x0 + (b & 3) * sub_w),
                                       (double)(y0 + ((b >> 2) & 3) * sub_w),
                                       (double)(z0 + ((b >> 4) & 3) * sub_w), sub_w);
            rem &= (rem - 1ULL);
        }
        return;
    }
    if (level == 1 || ((ptr & CBPHYS_LEAF_BIT) != 0u)) {
        cbphys_accum_bitplane64(M, mask, (double)x0, (double)y0, (double)z0);
        return;
    }
    uint32_t base = ptr & CBPHYS_PAYLOAD30;
    uint64_t rem  = mask;
    int rk = 0;
    while (rem != 0ULL) {
        int b = __builtin_ctzll(rem);
        uint32_t co = (base + (uint32_t)rk++) * 3u;
        cbphys_tree_moments_rec(nw, nw[co], nw[co + 1u], nw[co + 2u],
                                level - 1,
                                x0 + (b & 3) * sub_w,
                                y0 + ((b >> 2) & 3) * sub_w,
                                z0 + ((b >> 4) & 3) * sub_w, M);
        rem &= (rem - 1ULL);
    }
}

static inline int64_t cbphys_tree_mass_props(
    const uint32_t* nw,
    uint32_t rlo, uint32_t rhi, uint32_t rptr,
    int depth, double vsize, double density, double* out_d
) {
    CbphysMoments M;
    memset(&M, 0, sizeof(M));
    cbphys_tree_moments_rec(nw, rlo, rhi, rptr, depth, 0, 0, 0, &M);
    return cbphys_finalize_moments(&M, 1 << (depth * 2), vsize, density, out_d);
}

/* ============================================================================
 * 2. Re-Entrant 64-Bit `SWAR` `dilate64` + 6-Face Union-Find Island Analyzer
 *    Finds all connected solid (or occupied) islands in a `PyramidBlas64`.
 *    Writes per-brick island masks (`2 u32s` per brick per island up to `max_islands`)
 *    into `out_brick_masks` (`max_islands * num_bricks * 2` u32s) and voxel counts
 *    into `out_island_voxels[0..max_islands-1]`, sorted largest-island-first!
 * ============================================================================ */
typedef struct {
    int32_t  bx, by, bz;
    uint64_t mask;
    int32_t  uf_parent;
    int32_t  next_in_cell;
    int32_t  comp_slot;
} CbphysPatch;

static inline int32_t cbphys_uf_find(CbphysPatch* p, int32_t i) {
    while (p[i].uf_parent != i) {
        p[i].uf_parent = p[p[i].uf_parent].uf_parent;
        i = p[i].uf_parent;
    }
    return i;
}

static inline void cbphys_uf_union(CbphysPatch* p, int32_t a, int32_t b) {
    int32_t ra = cbphys_uf_find(p, a), rb = cbphys_uf_find(p, b);
    if (ra != rb) p[rb].uf_parent = ra;
}

static inline int cbphys_analyze_pyramid_islands(
    const uint32_t* dir,
    const uint32_t* hdr_words,
    int bdim,
    int solid_only,
    int max_islands,
    uint32_t* out_brick_masks,  /* [max_islands * num_bricks * 2] u32s */
    int* out_island_voxels      /* [max_islands] ints */
) {
    const int num_bricks = bdim * bdim * bdim;
    if (out_brick_masks && max_islands > 0) {
        memset(out_brick_masks, 0, (size_t)max_islands * (size_t)num_bricks * 2u * sizeof(uint32_t));
    }
    if (out_island_voxels && max_islands > 0) {
        memset(out_island_voxels, 0, (size_t)max_islands * sizeof(int));
    }

    /* Count upper-bound patches first */
    int cap_patches = 64;
    for (int b = 0; b < num_bricks; b++) {
        if (dir[b] != 0u) cap_patches += 4;
    }
    CbphysPatch* patches = (CbphysPatch*)malloc((size_t)cap_patches * sizeof(CbphysPatch));
    int32_t* cell_head   = (int32_t*)malloc((size_t)num_bricks * sizeof(int32_t));
    if (!patches || !cell_head) {
        free(patches); free(cell_head);
        return 0;
    }
    memset(cell_head, -1, (size_t)num_bricks * sizeof(int32_t));

    int n_patches = 0;
    for (int bz = 0; bz < bdim; bz++) {
        for (int by = 0; by < bdim; by++) {
            for (int bx = 0; bx < bdim; bx++) {
                int b_idx = (bz * bdim + by) * bdim + bx;
                uint32_t slot = dir[b_idx];
                if (slot == 0u) continue;
                uint64_t m = 0ULL;
                if ((slot & CBPHYS_FOLD_BIT) != 0u) {
                    if (solid_only && ((slot & CBPHYS_FOLD_LIQ_BIT) != 0u)) continue;
                    m = 0xFFFFFFFFFFFFFFFFULL;
                } else {
                    uint32_t pid = slot & CBPHYS_PAYLOAD30;
                    m = solid_only
                        ? cbphys_pack64(hdr_words[pid * 8u + 2u], hdr_words[pid * 8u + 3u])
                        : cbphys_pack64(hdr_words[pid * 8u + 0u], hdr_words[pid * 8u + 1u]);
                }
                if (m == 0ULL) continue;

                uint64_t rem = m;
                while (rem != 0ULL) {
                    if (n_patches >= cap_patches) {
                        cap_patches *= 2;
                        CbphysPatch* np = (CbphysPatch*)realloc(patches, (size_t)cap_patches * sizeof(CbphysPatch));
                        if (!np) { free(patches); free(cell_head); return 0; }
                        patches = np;
                    }
                    uint64_t comp = (rem == 0xFFFFFFFFFFFFFFFFULL) ? rem : (rem & (~rem + 1ULL));
                    if (comp != 0xFFFFFFFFFFFFFFFFULL) {
                        while (true) {
                            uint64_t nxt = cbphys_dilate64(comp, rem);
                            if (nxt == comp) break;
                            comp = nxt;
                        }
                    }
                    rem &= ~comp;
                    int idx = n_patches++;
                    patches[idx].bx = bx; patches[idx].by = by; patches[idx].bz = bz;
                    patches[idx].mask = comp;
                    patches[idx].uf_parent = idx;
                    patches[idx].comp_slot = -1;
                    patches[idx].next_in_cell = cell_head[b_idx];
                    cell_head[b_idx] = idx;
                }
            }
        }
    }

    if (n_patches == 0) {
        free(patches); free(cell_head);
        return 0;
    }

    /* 6-Face Bitmask Neighbor Union-Find */
    for (int i = 0; i < n_patches; i++) {
        int bx = patches[i].bx, by = patches[i].by, bz = patches[i].bz;
        uint64_t m = patches[i].mask;
        if (bx + 1 < bdim && (m & CBPHYS_FACE_PX)) {
            uint64_t sh = (m & CBPHYS_FACE_PX) >> 3;
            int nb = (bz * bdim + by) * bdim + (bx + 1);
            for (int j = cell_head[nb]; j >= 0; j = patches[j].next_in_cell)
                if (sh & (patches[j].mask & CBPHYS_FACE_NX)) cbphys_uf_union(patches, i, j);
        }
        if (by + 1 < bdim && (m & CBPHYS_FACE_PY)) {
            uint64_t sh = (m & CBPHYS_FACE_PY) >> 12;
            int nb = (bz * bdim + (by + 1)) * bdim + bx;
            for (int j = cell_head[nb]; j >= 0; j = patches[j].next_in_cell)
                if (sh & (patches[j].mask & CBPHYS_FACE_NY)) cbphys_uf_union(patches, i, j);
        }
        if (bz + 1 < bdim && (m & CBPHYS_FACE_PZ)) {
            uint64_t sh = (m & CBPHYS_FACE_PZ) >> 48;
            int nb = ((bz + 1) * bdim + by) * bdim + bx;
            for (int j = cell_head[nb]; j >= 0; j = patches[j].next_in_cell)
                if (sh & (patches[j].mask & CBPHYS_FACE_NZ)) cbphys_uf_union(patches, i, j);
        }
    }

    /* Group by root and sort largest-island-first (`island 0` = main parent body!) */
    int32_t roots[256];
    int     vcounts[256];
    int     n_comp = 0;
    for (int i = 0; i < n_patches; i++) {
        int32_t r = cbphys_uf_find(patches, i);
        int slot = -1;
        for (int k = 0; k < n_comp; k++) if (roots[k] == r) { slot = k; break; }
        if (slot < 0) {
            if (n_comp < 256) { slot = n_comp++; roots[slot] = r; vcounts[slot] = 0; }
            else slot = 255;
        }
        patches[i].comp_slot = slot;
        vcounts[slot] += __builtin_popcountll(patches[i].mask);
    }

    int order[256];
    for (int k = 0; k < n_comp; k++) order[k] = k;
    for (int a = 0; a < n_comp; a++) {
        for (int b = a + 1; b < n_comp; b++) {
            if (vcounts[order[b]] > vcounts[order[a]]) {
                int t = order[a]; order[a] = order[b]; order[b] = t;
            }
        }
    }
    int inv_order[256];
    for (int rank = 0; rank < n_comp; rank++) inv_order[order[rank]] = rank;

    int kept = (n_comp < max_islands) ? n_comp : max_islands;
    if (out_island_voxels) {
        for (int r = 0; r < kept; r++) out_island_voxels[r] = vcounts[order[r]];
    }
    if (out_brick_masks && kept > 0) {
        for (int i = 0; i < n_patches; i++) {
            int rank = inv_order[patches[i].comp_slot];
            if (rank >= kept) rank = 0; /* fold excess tiny dust back into parent */
            int b_idx = (patches[i].bz * bdim + patches[i].by) * bdim + patches[i].bx;
            size_t base = ((size_t)rank * (size_t)num_bricks + (size_t)b_idx) * 2u;
            out_brick_masks[base + 0u] |= (uint32_t)(patches[i].mask & 0xFFFFFFFFULL);
            out_brick_masks[base + 1u] |= (uint32_t)(patches[i].mask >> 32);
        }
    }

    free(patches);
    free(cell_head);
    return n_comp;
}

/* ============================================================================
 * 3. Direct Surface-Strided Dual-`PyramidBlas64` Bitmask Voxel-vs-Voxel Narrowphase
 *    Returns number of generated contacts (`0 .. max_contacts`), writing 7 doubles
 *    per contact into `out_contacts`: `[px, py, pz, nx, ny, nz, depth]`.
 *    Normal `n` points from B -> A (pushes A out of B).
 * ============================================================================ */
static inline void cbphys_qrot(const double q[4], double vx, double vy, double vz, double* ox, double* oy, double* oz) {
    double tx = 2.0 * (q[1]*vz - q[2]*vy);
    double ty = 2.0 * (q[2]*vx - q[0]*vz);
    double tz = 2.0 * (q[0]*vy - q[1]*vx);
    *ox = vx + q[3]*tx + (q[1]*tz - q[2]*ty);
    *oy = vy + q[3]*ty + (q[2]*tx - q[0]*tz);
    *oz = vz + q[3]*tz + (q[0]*ty - q[1]*tx);
}

static inline int cbphys_pyr_solid_at(const uint32_t* dir, const uint32_t* hdr, int bdim, int solid_only, int vx, int vy, int vz) {
    int dim = bdim * 4;
    if (vx < 0 || vy < 0 || vz < 0 || vx >= dim || vy >= dim || vz >= dim) return 0;
    uint32_t slot = dir[((vz >> 2) * bdim + (vy >> 2)) * bdim + (vx >> 2)];
    if (slot == 0u) return 0;
    if ((slot & CBPHYS_FOLD_BIT) != 0u) {
        return (solid_only && ((slot & CBPHYS_FOLD_LIQ_BIT) != 0u)) ? 0 : 1;
    }
    uint32_t pid = slot & CBPHYS_PAYLOAD30;
    uint64_t m = solid_only
        ? cbphys_pack64(hdr[pid * 8u + 2u], hdr[pid * 8u + 3u])
        : cbphys_pack64(hdr[pid * 8u + 0u], hdr[pid * 8u + 1u]);
    int bit = (vx & 3) | ((vy & 3) << 2) | ((vz & 3) << 4);
    return (int)((m >> bit) & 1ULL);
}

static inline int cbphys_collide_pyramids_fine_into_coarse(
    const uint32_t* dir_A, const uint32_t* hdr_A, int bdim_A, const double pose_A[12], /* vs_A <= vs_B */
    const uint32_t* dir_B, const uint32_t* hdr_B, int bdim_B, const double pose_B[12],
    int solid_only,
    int max_contacts,
    double normal_sign,
    double* out_contacts /* 7 * max_contacts */
) {
    if (max_contacts <= 0) return 0;
    const int dim_A = bdim_A * 4, dim_B = bdim_B * 4;
    const double vs_A = pose_A[11], vs_B = pose_B[11];
    const double half_A = 0.5 * (double)dim_A, half_B = 0.5 * (double)dim_B;
    const double rad_B  = half_B * vs_B * 1.7320508075688772;
    int n_out = 0;

    for (int bz = 0; bz < bdim_A && n_out < max_contacts; bz++) {
        for (int by = 0; by < bdim_A && n_out < max_contacts; by++) {
            for (int bx = 0; bx < bdim_A && n_out < max_contacts; bx++) {
                uint32_t slotA = dir_A[(bz * bdim_A + by) * bdim_A + bx];
                if (slotA == 0u) continue;
                uint64_t mA = 0ULL;
                if ((slotA & CBPHYS_FOLD_BIT) != 0u) {
                    if (solid_only && ((slotA & CBPHYS_FOLD_LIQ_BIT) != 0u)) continue;
                    /* Skip completely buried interior bricks! */
                    if (bx > 0 && bx + 1 < bdim_A && by > 0 && by + 1 < bdim_A && bz > 0 && bz + 1 < bdim_A) {
                        if ((dir_A[(bz*bdim_A+by)*bdim_A+(bx-1)] & CBPHYS_FOLD_BIT) &&
                            (dir_A[(bz*bdim_A+by)*bdim_A+(bx+1)] & CBPHYS_FOLD_BIT) &&
                            (dir_A[(bz*bdim_A+(by-1))*bdim_A+bx] & CBPHYS_FOLD_BIT) &&
                            (dir_A[(bz*bdim_A+(by+1))*bdim_A+bx] & CBPHYS_FOLD_BIT) &&
                            (dir_A[((bz-1)*bdim_A+by)*bdim_A+bx] & CBPHYS_FOLD_BIT) &&
                            (dir_A[((bz+1)*bdim_A+by)*bdim_A+bx] & CBPHYS_FOLD_BIT)) continue;
                    }
                    mA = 0xFFFFFFFFFFFFFFFFULL;
                } else {
                    uint32_t pidA = slotA & CBPHYS_PAYLOAD30;
                    mA = solid_only
                        ? cbphys_pack64(hdr_A[pidA * 8u + 2u], hdr_A[pidA * 8u + 3u])
                        : cbphys_pack64(hdr_A[pidA * 8u + 0u], hdr_A[pidA * 8u + 1u]);
                }
                if (mA == 0ULL) continue;

                /* Coarse brick-sphere vs B-sphere prune */
                double bcx = ((double)(bx * 4 + 2) - half_A) * vs_A;
                double bcy = ((double)(by * 4 + 2) - half_A) * vs_A;
                double bcz = ((double)(bz * 4 + 2) - half_A) * vs_A;
                double rwx, rwy, rwz;
                cbphys_qrot(&pose_A[3], bcx, bcy, bcz, &rwx, &rwy, &rwz);
                double dxB = (pose_A[0] + rwx) - pose_B[0];
                double dyB = (pose_A[1] + rwy) - pose_B[1];
                double dzB = (pose_A[2] + rwz) - pose_B[2];
                double max_r = rad_B + 4.5 * vs_A;
                if (dxB*dxB + dyB*dyB + dzB*dzB > max_r * max_r) continue;

                uint64_t rem = mA;
                while (rem != 0ULL && n_out < max_contacts) {
                    int bit = __builtin_ctzll(rem);
                    rem &= (rem - 1ULL);
                    int vxA = bx * 4 + (bit & 3);
                    int vyA = by * 4 + ((bit >> 2) & 3);
                    int vzA = bz * 4 + ((bit >> 4) & 3);

                    /* Skip buried interior voxels of A so only true surface shell emits contacts */
                    if (cbphys_pyr_solid_at(dir_A, hdr_A, bdim_A, solid_only, vxA - 1, vyA, vzA) &&
                        cbphys_pyr_solid_at(dir_A, hdr_A, bdim_A, solid_only, vxA + 1, vyA, vzA) &&
                        cbphys_pyr_solid_at(dir_A, hdr_A, bdim_A, solid_only, vxA, vyA - 1, vzA) &&
                        cbphys_pyr_solid_at(dir_A, hdr_A, bdim_A, solid_only, vxA, vyA + 1, vzA) &&
                        cbphys_pyr_solid_at(dir_A, hdr_A, bdim_A, solid_only, vxA, vyA, vzA - 1) &&
                        cbphys_pyr_solid_at(dir_A, hdr_A, bdim_A, solid_only, vxA, vyA, vzA + 1)) {
                        continue;
                    }

                    double lxA = ((double)vxA + 0.5 - half_A) * vs_A;
                    double lyA = ((double)vyA + 0.5 - half_A) * vs_A;
                    double lzA = ((double)vzA + 0.5 - half_A) * vs_A;
                    double wx, wy, wz;
                    cbphys_qrot(&pose_A[3], lxA, lyA, lzA, &wx, &wy, &wz);
                    wx += pose_A[0]; wy += pose_A[1]; wz += pose_A[2];

                    double relx = wx - pose_B[0], rely = wy - pose_B[1], relz = wz - pose_B[2];
                    double bxL, byL, bzL;
                    cbphys_qrot(&pose_B[7], relx, rely, relz, &bxL, &byL, &bzL);
                    double fvxB = bxL / vs_B + half_B;
                    double fvyB = byL / vs_B + half_B;
                    double fvzB = bzL / vs_B + half_B;
                    int vxB = (int)floor(fvxB), vyB = (int)floor(fvyB), vzB = (int)floor(fvzB);

                    if (cbphys_pyr_solid_at(dir_B, hdr_B, bdim_B, solid_only, vxB, vyB, vzB)) {
                        int s_nx = cbphys_pyr_solid_at(dir_B, hdr_B, bdim_B, solid_only, vxB - 1, vyB, vzB);
                        int s_px = cbphys_pyr_solid_at(dir_B, hdr_B, bdim_B, solid_only, vxB + 1, vyB, vzB);
                        int s_ny = cbphys_pyr_solid_at(dir_B, hdr_B, bdim_B, solid_only, vxB, vyB - 1, vzB);
                        int s_py = cbphys_pyr_solid_at(dir_B, hdr_B, bdim_B, solid_only, vxB, vyB + 1, vzB);
                        int s_nz = cbphys_pyr_solid_at(dir_B, hdr_B, bdim_B, solid_only, vxB, vyB, vzB - 1);
                        int s_pz = cbphys_pyr_solid_at(dir_B, hdr_B, bdim_B, solid_only, vxB, vyB, vzB + 1);

                        /* Measure exact sub-voxel distance to nearest exposed air face of `vxB`! */
                        double fx = fvxB - (double)vxB;
                        double fy = fvyB - (double)vyB;
                        double fz = fvzB - (double)vzB;
                        double best_d = 1.0e30;
                        double fnx = 0.0, fny = 0.0, fnz = 0.0;
                        if (!s_nx && fx * vs_B < best_d)         { best_d = fx * vs_B;         fnx = -1.0; fny =  0.0; fnz =  0.0; }
                        if (!s_px && (1.0 - fx) * vs_B < best_d) { best_d = (1.0 - fx) * vs_B; fnx =  1.0; fny =  0.0; fnz =  0.0; }
                        if (!s_ny && fy * vs_B < best_d)         { best_d = fy * vs_B;         fnx =  0.0; fny = -1.0; fnz =  0.0; }
                        if (!s_py && (1.0 - fy) * vs_B < best_d) { best_d = (1.0 - fy) * vs_B; fnx =  0.0; fny =  1.0; fnz =  0.0; }
                        if (!s_nz && fz * vs_B < best_d)         { best_d = fz * vs_B;         fnx =  0.0; fny =  0.0; fnz = -1.0; }
                        if (!s_pz && (1.0 - fz) * vs_B < best_d) { best_d = (1.0 - fz) * vs_B; fnx =  0.0; fny =  0.0; fnz =  1.0; }

                        double gx = (double)(s_nx - s_px);
                        double gy = (double)(s_ny - s_py);
                        double gz = (double)(s_nz - s_pz);
                        double gl = sqrt(gx*gx + gy*gy + gz*gz);
                        double nwx, nwy, nwz;
                        int open_faces = (!s_nx) + (!s_px) + (!s_ny) + (!s_py) + (!s_nz) + (!s_pz);
                        if (open_faces == 1) {
                            /* Flat voxel wall -> exact face normal prevents stair-step snagging */
                            cbphys_qrot(&pose_B[3], fnx, fny, fnz, &nwx, &nwy, &nwz);
                        } else if (gl > 1.0e-6) {
                            cbphys_qrot(&pose_B[3], gx / gl, gy / gl, gz / gl, &nwx, &nwy, &nwz);
                        } else {
                            double rl = sqrt(relx*relx + rely*rely + relz*relz);
                            if (rl > 1.0e-9) { nwx = relx / rl; nwy = rely / rl; nwz = relz / rl; }
                            else { nwx = 0.0; nwy = 1.0; nwz = 0.0; }
                        }

                        double pen = ((best_d < 1.0e20) ? best_d : (0.5 * vs_B)) + 0.5 * vs_A;
                        if (pen < 0.001 * vs_A) pen = 0.001 * vs_A;
                        if (pen > 1.5 * vs_B)   pen = 1.5 * vs_B;

                        double* dst = &out_contacts[n_out * 7];
                        dst[0] = wx;
                        dst[1] = wy;
                        dst[2] = wz;
                        dst[3] = nwx * normal_sign;
                        dst[4] = nwy * normal_sign;
                        dst[5] = nwz * normal_sign;
                        dst[6] = pen;
                        n_out++;
                    } else {
                        /* Outer `0.5 * vs_A` voxel-skin test (`C^0`-continuous with inner sub-voxel branch!):
                         * Since `vs_A <= vs_B`, `h_rat = 0.5 * vs_A / vs_B <= 0.5` spans at most 2 cells/axis. */
                        const double rad_skin = 0.5 * vs_A;
                        const double h_rat    = rad_skin / vs_B;
                        int x0 = (int)floor(fvxB - h_rat), x1 = (int)floor(fvxB + h_rat);
                        int y0 = (int)floor(fvyB - h_rat), y1 = (int)floor(fvyB + h_rat);
                        int z0 = (int)floor(fvzB - h_rat), z1 = (int)floor(fvzB + h_rat);
                        double best_d2 = rad_skin * rad_skin;
                        double best_dx = 0.0, best_dy = 0.0, best_dz = 0.0;
                        int    hit_skin = 0;

                        for (int cz = z0; cz <= z1; cz++) {
                            for (int cy = y0; cy <= y1; cy++) {
                                for (int cx = x0; cx <= x1; cx++) {
                                    if (!cbphys_pyr_solid_at(dir_B, hdr_B, bdim_B, solid_only, cx, cy, cz)) continue;
                                    double bmin_x = ((double)cx - half_B) * vs_B, bmax_x = bmin_x + vs_B;
                                    double bmin_y = ((double)cy - half_B) * vs_B, bmax_y = bmin_y + vs_B;
                                    double bmin_z = ((double)cz - half_B) * vs_B, bmax_z = bmin_z + vs_B;
                                    double px = (bxL < bmin_x) ? bmin_x : ((bxL > bmax_x) ? bmax_x : bxL);
                                    double py = (byL < bmin_y) ? bmin_y : ((byL > bmax_y) ? bmax_y : byL);
                                    double pz = (bzL < bmin_z) ? bmin_z : ((bzL > bmax_z) ? bmax_z : bzL);
                                    double sdx = bxL - px, sdy = byL - py, sdz = bzL - pz;
                                    double d2 = sdx*sdx + sdy*sdy + sdz*sdz;
                                    if (d2 < best_d2 && d2 > 1.0e-24) {
                                        best_d2  = d2;
                                        best_dx  = sdx;
                                        best_dy  = sdy;
                                        best_dz  = sdz;
                                        hit_skin = 1;
                                    }
                                }
                            }
                        }

                        if (hit_skin) {
                            double dist = sqrt(best_d2);
                            double invd = 1.0 / dist;
                            double nwx, nwy, nwz;
                            cbphys_qrot(&pose_B[3], best_dx * invd, best_dy * invd, best_dz * invd, &nwx, &nwy, &nwz);
                            double pen = rad_skin - dist;
                            if (pen > 1.0e-7 * vs_A) {
                                double* dst = &out_contacts[n_out * 7];
                                dst[0] = wx - nwx * dist;
                                dst[1] = wy - nwy * dist;
                                dst[2] = wz - nwz * dist;
                                dst[3] = nwx * normal_sign;
                                dst[4] = nwy * normal_sign;
                                dst[5] = nwz * normal_sign;
                                dst[6] = pen;
                                n_out++;
                            }
                        }
                    }
                }
            }
        }
    }
    return n_out;
}

/* Scale-order-symmetric narrowphase wrapper: always marches the finer-voxel body (`vs_fine <= vs_coarse`)
 * and flips contact normals so `normal` always points from `B -> A` (pushing `A` out of `B`)! */
static inline int cbphys_collide_pyramids(
    const uint32_t* dir_A, const uint32_t* hdr_A, int bdim_A, const double pose_A[12],
    const uint32_t* dir_B, const uint32_t* hdr_B, int bdim_B, const double pose_B[12],
    int solid_only,
    int max_contacts,
    double* out_contacts
) {
    if (pose_A[11] <= pose_B[11]) {
        return cbphys_collide_pyramids_fine_into_coarse(
            dir_A, hdr_A, bdim_A, pose_A,
            dir_B, hdr_B, bdim_B, pose_B,
            solid_only, max_contacts, 1.0, out_contacts);
    } else {
        return cbphys_collide_pyramids_fine_into_coarse(
            dir_B, hdr_B, bdim_B, pose_B,
            dir_A, hdr_A, bdim_A, pose_A,
            solid_only, max_contacts, -1.0, out_contacts);
    }
}

/* ============================================================================
 * 4. 1D `SWAR` Axis-Projection Tight Bounds & Void-Slab Bisect Pre-Filter
 *    Projects a `PyramidBlas64` (`dim <= 256`) onto 3 x 256-bit axis bitmasks
 *    in pure 64-bit register ops; writes `out_bounds[9]`:
 *      `[empty_flag, min_x, max_x, min_y, max_y, min_z, max_z, split_axis, split_coord]`
 *    (`split_axis == -1` if contiguous on all 3 axes; `0/1/2` if a void slab bisects!)
 * ============================================================================ */
static inline void cbphys_axis_project_pyramid(
    const uint32_t* dir,
    const uint32_t* hdr_words,
    int bdim,
    int solid_only,
    int out_info[9]
) {
    uint64_t px[4] = {0, 0, 0, 0};
    uint64_t py[4] = {0, 0, 0, 0};
    uint64_t pz[4] = {0, 0, 0, 0};

    for (int bz = 0; bz < bdim; bz++) {
        for (int by = 0; by < bdim; by++) {
            for (int bx = 0; bx < bdim; bx++) {
                uint32_t slot = dir[(bz * bdim + by) * bdim + bx];
                if (slot == 0u) continue;
                uint64_t px4 = 0ULL, py4 = 0ULL, pz4 = 0ULL;
                if ((slot & CBPHYS_FOLD_BIT) != 0u) {
                    if (solid_only && ((slot & CBPHYS_FOLD_LIQ_BIT) != 0u)) continue;
                    px4 = 0xFULL; py4 = 0xFULL; pz4 = 0xFULL;
                } else {
                    uint32_t pid = slot & CBPHYS_PAYLOAD30;
                    uint64_t m = solid_only
                        ? cbphys_pack64(hdr_words[pid * 8u + 2u], hdr_words[pid * 8u + 3u])
                        : cbphys_pack64(hdr_words[pid * 8u + 0u], hdr_words[pid * 8u + 1u]);
                    if (m == 0ULL) continue;
                    uint64_t m16 = (m | (m >> 16) | (m >> 32) | (m >> 48)) & 0xFFFFULL;
                    px4 = (m16 | (m16 >> 4) | (m16 >> 8) | (m16 >> 12)) & 0xFULL;
                    py4 = ((m16 & 0x000FULL) ? 1ULL : 0ULL)
                        | (((m16 & 0x00F0ULL) ? 1ULL : 0ULL) << 1)
                        | (((m16 & 0x0F00ULL) ? 1ULL : 0ULL) << 2)
                        | (((m16 & 0xF000ULL) ? 1ULL : 0ULL) << 3);
                    pz4 = ((m & 0xFFFFULL) ? 1ULL : 0ULL)
                        | ((((m >> 16) & 0xFFFFULL) ? 1ULL : 0ULL) << 1)
                        | ((((m >> 32) & 0xFFFFULL) ? 1ULL : 0ULL) << 2)
                        | ((((m >> 48) & 0xFFFFULL) ? 1ULL : 0ULL) << 3);
                }
                int vx0 = bx * 4, vy0 = by * 4, vz0 = bz * 4;
                px[vx0 >> 6] |= (px4 << (vx0 & 63));
                py[vy0 >> 6] |= (py4 << (vy0 & 63));
                pz[vz0 >> 6] |= (pz4 << (vz0 & 63));
            }
        }
    }

    const uint64_t* axes[3] = { px, py, pz };
    int mins[3] = {-1, -1, -1}, maxs[3] = {-1, -1, -1};
    int split_ax = -1, split_c = -1;
    int dim = bdim * 4;

    for (int a = 0; a < 3; a++) {
        for (int c = 0; c < dim; c++) {
            int bit = (int)((axes[a][c >> 6] >> (c & 63)) & 1ULL);
            if (bit) {
                if (mins[a] < 0) mins[a] = c;
                maxs[a] = c;
            }
        }
        if (mins[a] < 0) {
            out_info[0] = 1; /* empty */
            for (int k = 1; k < 7; k++) out_info[k] = 0;
            out_info[7] = -1; out_info[8] = -1;
            return;
        }
        if (split_ax < 0) {
            for (int c = mins[a] + 1; c < maxs[a]; c++) {
                int bit = (int)((axes[a][c >> 6] >> (c & 63)) & 1ULL);
                if (!bit) { split_ax = a; split_c = c; break; }
            }
        }
    }

    out_info[0] = 0;
    out_info[1] = mins[0]; out_info[2] = maxs[0];
    out_info[3] = mins[1]; out_info[4] = maxs[1];
    out_info[5] = mins[2]; out_info[6] = maxs[2];
    out_info[7] = split_ax;
    out_info[8] = split_c;
}

#endif /* CARP_BLAS_PHYS_BITS_H */
