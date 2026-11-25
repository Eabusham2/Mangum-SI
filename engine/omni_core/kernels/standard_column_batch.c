#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <CommonCrypto/CommonDigest.h>
#include <string.h>

/* Original Standard int64 singleton-batch column label preimage. Nothing
 * is retained across calls, and neither its byte order nor the SHA changes. */
static PyObject *labels(PyObject *self, PyObject *arg) {
    (void)self;
    static const char header[] = "((1,), 'torch.int64')";
    static const char hex[] = "0123456789abcdef";
    Py_buffer view;
    if (!PyMemoryView_Check(arg) || PyObject_GetBuffer(arg, &view, PyBUF_SIMPLE) < 0) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "Expected a contiguous CPU byte view");
        return NULL;
    }
    if (view.len < 0 || view.len > 65536 || view.len % 8) {
        PyBuffer_Release(&view);
        PyErr_SetString(PyExc_ValueError, "Expected a bounded int64 byte view");
        return NULL;
    }
    const Py_ssize_t columns = view.len / 8;
    PyObject *out = PyTuple_New(columns);
    if (out == NULL) {
        PyBuffer_Release(&view);
        return NULL;
    }
    unsigned char preimage[sizeof(header) - 1 + 8], digest[CC_SHA256_DIGEST_LENGTH];
    char text[CC_SHA256_DIGEST_LENGTH * 2];
    memcpy(preimage, header, sizeof(header) - 1);
    for (Py_ssize_t index = 0; index < columns; ++index) {
        memcpy(preimage + sizeof(header) - 1, (const char *)view.buf + 8 * index, 8);
        CC_SHA256(preimage, sizeof(preimage), digest);
        for (size_t byte = 0; byte < sizeof(digest); ++byte) {
            text[2 * byte] = hex[digest[byte] >> 4];
            text[2 * byte + 1] = hex[digest[byte] & 15];
        }
        PyObject *label = PyUnicode_FromStringAndSize(text, sizeof(text));
        if (label == NULL) {
            Py_DECREF(out);
            PyBuffer_Release(&view);
            return NULL;
        }
        PyTuple_SET_ITEM(out, index, label);
    }
    PyBuffer_Release(&view);
    return out;
}

static PyMethodDef methods[] = {{"labels", labels, METH_O, NULL}, {NULL, NULL, 0, NULL}};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_standard_column_batch", NULL, 0, methods};
PyMODINIT_FUNC PyInit__standard_column_batch(void) {
    PyObject *result = PyModule_Create(&module);
    if (result != NULL && PyModule_AddIntConstant(result, "ABI", 1) < 0) {
        Py_DECREF(result);
        return NULL;
    }
    return result;
}
