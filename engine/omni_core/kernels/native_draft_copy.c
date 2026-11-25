#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <string.h>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define OMNI_COPY_NEON 1
#endif

/* TensorFold core/copy_index.zig's newest-first search, adapted to Omni's
 * separate copy cutoff and four-token voting. No token index or sample is
 * retained. After a linear comparison budget, a reverse Z pass bounds the
 * total work on almost-periodic inputs without changing any winner. */
enum { MAX_WINDOW = 1024, VOCAB = 261, MAX_DEPTH = 8 };

static void reverse_lengths(const uint32_t *ids, size_t n, uint16_t *lengths) {
    lengths[0] = (uint16_t)n;
    size_t left = 0, right = 0;
    for (size_t d = 1; d < n; ++d) {
        size_t shared = d < right ? lengths[d - left] : 0;
        if (d < right && shared > right - d) shared = right - d;
        while (d + shared < n && ids[n - 1 - shared] == ids[n - 1 - d - shared]) ++shared;
        lengths[d] = (uint16_t)shared;
        if (d + shared > right) {
            left = d;
            right = d + shared;
        }
    }
}

static inline __attribute__((always_inline)) void copy_ends(
        const uint32_t *ids, size_t n, size_t depth, size_t *ends,
        int sparse_mode, int block_mode, int all_depths) {
    const uint32_t last = ids[n - 1], previous = ids[n - 2], third = ids[n - 3];
    const uint32_t fourth = n >= 4 ? ids[n - 4] : 0;
    const size_t cutoff = depth < n ? n - depth : 0;
    uint16_t counts[VOCAB] = {0}, newest[VOCAB], lengths[MAX_WINDOW];
    size_t copy_size = 1, suffix_size = 1, comparisons = 0;
    size_t copy_sizes[MAX_DEPTH];
    uint16_t vote_count = 0, vote_end = 0;
    int have_lengths = 0;
    const size_t suffix_slot = all_depths ? depth : 1;
    ends[0] = ends[suffix_slot] = 0;
    if (all_depths) for (size_t i = 0; i < depth; ++i) { copy_sizes[i] = 1; ends[i] = 0; }
#ifdef OMNI_COPY_NEON
    // TensorFold's last-ID occurrence bucket, obtained from these already
    // validated IDs in one pass. Carry the next unvisited end into the
    // original scanner if this window is repetitive; never rescan a probe.
    unsigned sparse = 8u;
    const uint32x4_t wanted = vdupq_n_u32(last), ranks = {1, 2, 3, 4};
#endif
    for (size_t end = n - 1; end >= 2; --end) {
#ifdef OMNI_COPY_NEON
        if (sparse_mode && sparse && end >= 5) {
            const uint32x4_t matches = vceqq_u32(vld1q_u32(ids + end - 4), wanted);
            const unsigned latest = vmaxvq_u32(vandq_u32(matches, ranks));
            if (latest == 0) { end -= 3; continue; }
            end -= 4 - latest;
            --sparse;
        }
#endif
        if (ids[end - 1] != last || ids[end - 2] != previous) continue;
        size_t shared = 2;
        if (end >= 3 && ids[end - 3] == third) {
            shared = 3;
            if (end >= 4 && ids[end - 4] == fourth) {
                shared = 4;
                const uint32_t following = ids[end];
                if (counts[following] == 0) newest[following] = (uint16_t)end;
                const uint16_t hits = ++counts[following], latest = newest[following];
                if (hits > vote_count || (hits == vote_count && latest > vote_end)) {
                    vote_count = hits;
                    vote_end = latest;
                }
            }
        }
        // As in TensorFold's CopyIndex, visit each eligible occurrence once.
        // A shallower copy has all of a deeper copy's eligible ends, and
        // may additionally start closer to the tail. Suffix and vote do
        // not depend on copy depth at all.
        const size_t eligible = n - end < depth ? n - end : depth;
        const int can_suffix = end > suffix_size;
        const int can_copy = all_depths ? end > copy_sizes[eligible - 1] : end <= cutoff && end > copy_size;
        if (!can_suffix && !can_copy) continue;
        if (shared == 4) {
            if (have_lengths) shared = lengths[n - end];
            else {
#ifdef OMNI_COPY_NEON
                // TensorFold's fixed-run equality, retaining the original
                // per-ID budget and first scalar mismatch at short tails.
                if (block_mode) while (end - shared >= 4 && 2 * n - comparisons >= 4
                        && memcmp(ids + end - shared - 4, ids + n - shared - 4, 4 * sizeof(*ids)) == 0) {
                    shared += 4;
                    comparisons += 4;
                }
#endif
                while (shared < end) {
                    if (comparisons == 2 * n) {
                        reverse_lengths(ids, n, lengths);
                        have_lengths = 1;
                        shared = lengths[n - end];
                        break;
                    }
                    ++comparisons;
                    if (ids[end - 1 - shared] != ids[n - 1 - shared]) break;
                    ++shared;
                }
            }
        }
        if (all_depths) {
            if (can_copy) for (size_t i = 0; i < eligible; ++i) {
                if (shared > copy_sizes[i]) { copy_sizes[i] = shared; ends[i] = end; }
            }
        } else if (can_copy && shared > copy_size) {
            copy_size = shared;
            ends[0] = end;
        }
        if (can_suffix && shared > suffix_size) {
            suffix_size = shared;
            ends[suffix_slot] = end;
        }
    }
    ends[suffix_slot + 1] = vote_end;
}

#ifdef OMNI_COPY_NEON
static inline int sparse_last_id(const uint32_t *ids, size_t n) {
    // Last-ID recurrence in the existing decoded tail costs four loads,
    // not a separate probe over the window or another Python conversion.
    const uint32x4_t wanted = vdupq_n_u32(ids[n - 1]);
    const uint32_t *front = ids + n - 17;
    const uint32x4_t a = vorrq_u32(vceqq_u32(vld1q_u32(front), wanted), vceqq_u32(vld1q_u32(front + 4), wanted));
    const uint32x4_t b = vorrq_u32(vceqq_u32(vld1q_u32(front + 8), wanted), vceqq_u32(vld1q_u32(front + 12), wanted));
    return vmaxvq_u32(vorrq_u32(a, b)) == 0;
}
#endif

static inline __attribute__((always_inline)) PyObject *paths_for_ends(PyObject *tokens, const uint32_t *ids, size_t n,
        size_t depth, uint32_t eos, const size_t *ends) {
    size_t begin[3], sizes[3], groups = 0;
    for (size_t i = 0; i < 3; ++i) {
        const size_t start = ends[i];
        if (start == 0) continue;
        size_t tail = start, limit = start + depth;
        if (limit > n) limit = n;
        while (tail < limit) if (ids[tail++] == eos) break;
        const size_t size = tail - start;
        size_t old = 0;
        for (; old < groups; ++old) {
            if (size == sizes[old] && !memcmp(ids + begin[old], ids + start, size * sizeof(*ids))) break;
        }
        if (old == groups) {
            begin[groups] = start;
            sizes[groups++] = size;
        }
    }
    PyObject *result = PyTuple_New((Py_ssize_t)groups);
    if (result == NULL) return NULL;
    for (size_t i = 0; i < groups; ++i) {
        PyObject *path = PyTuple_GetSlice(tokens, (Py_ssize_t)begin[i], (Py_ssize_t)(begin[i] + sizes[i]));
        if (path == NULL) {
            Py_DECREF(result);
            return NULL;
        }
        PyTuple_SET_ITEM(result, (Py_ssize_t)i, path);
    }
    return result;
}

static inline __attribute__((always_inline)) PyObject *lookup_core(
        PyObject *const *args, Py_ssize_t nargs, int all_depths) {
    if (nargs != 3 || !PyTuple_CheckExact(args[0]) || !PyLong_CheckExact(args[1])
            || !PyLong_CheckExact(args[2])) return PyTuple_New(0);
    const Py_ssize_t n = PyTuple_GET_SIZE(args[0]);
    if (n < 3 || n > MAX_WINDOW) return PyTuple_New(0);
    const long depth = PyLong_AsLong(args[1]);
    if (depth < 1 || depth > MAX_DEPTH) {
        if (PyErr_Occurred()) PyErr_Clear();
        return PyTuple_New(0);
    }
    const long eos = PyLong_AsLong(args[2]);
    if (eos < 0 || eos >= VOCAB) {
        if (PyErr_Occurred()) PyErr_Clear();
        return PyTuple_New(0);
    }
    uint32_t ids[MAX_WINDOW];
    size_t ends[all_depths ? MAX_DEPTH + 2 : 3];
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject *id = PyTuple_GET_ITEM(args[0], i);
        if (!PyLong_CheckExact(id)) return PyTuple_New(0);
        const long word = PyLong_AsLong(id);
        if (word < 0 || word >= VOCAB) {
            if (PyErr_Occurred()) PyErr_Clear();
            return PyTuple_New(0);
        }
        ids[i] = (uint32_t)word;
    }
#ifdef OMNI_COPY_NEON
    if (n >= 512 && sparse_last_id(ids, (size_t)n)) copy_ends(ids, (size_t)n, (size_t)depth, ends, 1, 0, all_depths);
    // Keep the short/dense loop literal unless the validated tail already
    // proves an eight-ID recurring run at the measured seven-ID period.
    else if (n >= 64 && ids[n - 1] == ids[n - 8]
            && memcmp(ids + n - 8, ids + n - 15, 8 * sizeof(*ids)) == 0)
        copy_ends(ids, (size_t)n, (size_t)depth, ends, 0, 1, all_depths);
    else
#endif
    copy_ends(ids, (size_t)n, (size_t)depth, ends, 0, 0, all_depths);
    if (!all_depths) return paths_for_ends(args[0], ids, (size_t)n, (size_t)depth, (uint32_t)eos, ends);
    PyObject *result = PyTuple_New(depth);
    if (result == NULL) return NULL;
    for (size_t i = 0; i < (size_t)depth; ++i) {
        const size_t winners[] = {ends[i], ends[depth], ends[depth + 1]};
        PyObject *paths = paths_for_ends(args[0], ids, (size_t)n, i + 1, (uint32_t)eos, winners);
        if (paths == NULL) {
            Py_DECREF(result);
            return NULL;
        }
        PyTuple_SET_ITEM(result, (Py_ssize_t)i, paths);
    }
    return result;
}

static PyObject *lookup(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    (void)self;
    return lookup_core(args, nargs, 0);
}

static PyObject *lookup_depths(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    (void)self;
    return lookup_core(args, nargs, 1);
}

static PyMethodDef methods[] = {
    {"lookup", (PyCFunction)(void(*)(void))lookup, METH_FASTCALL, NULL},
    {"lookup_depths", (PyCFunction)(void(*)(void))lookup_depths, METH_FASTCALL, NULL}, {NULL, NULL, 0, NULL},
};
static struct PyModuleDef module = {
    .m_base = PyModuleDef_HEAD_INIT, .m_name = "_native_draft_copy", .m_size = -1, .m_methods = methods,
};

PyMODINIT_FUNC PyInit__native_draft_copy(void) {
    PyObject *result = PyModule_Create(&module);
    if (result != NULL && PyModule_AddIntConstant(result, "ABI", 1) < 0) {
        Py_DECREF(result);
        return NULL;
    }
    return result;
}
