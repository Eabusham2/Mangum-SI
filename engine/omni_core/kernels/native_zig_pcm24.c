#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stddef.h>

extern int omni_pcm24_f32(const unsigned char *, size_t, float *, size_t);

static PyObject *decode(PyObject *module, PyObject *input) {
    if (!PyBytes_CheckExact(input)) Py_RETURN_NONE;
    Py_ssize_t size = PyBytes_GET_SIZE(input);
    if (size < 3 || size > 65536 || size % 3 != 0) Py_RETURN_NONE;
    Py_ssize_t count = size / 3;
    PyObject *output = PyByteArray_FromStringAndSize(NULL, count * (Py_ssize_t)sizeof(float));
    if (!output) return NULL;
    if (omni_pcm24_f32((const unsigned char *)PyBytes_AS_STRING(input), (size_t)size,
            (float *)PyByteArray_AS_STRING(output), (size_t)count)) {
        Py_DECREF(output);
        PyErr_SetString(PyExc_RuntimeError, "Native PCM24 conversion rejected an admitted buffer");
        return NULL;
    }
    return output;
}

static PyMethodDef methods[] = {{"decode", decode, METH_O, NULL}, {NULL, NULL, 0, NULL}};
static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_native_zig_pcm24", NULL, -1, methods, NULL, NULL, NULL, NULL,
};

PyMODINIT_FUNC PyInit__native_zig_pcm24(void) {
    PyObject *result = PyModule_Create(&module);
    if (result && PyModule_AddIntConstant(result, "ABI", 1) < 0) {
        Py_DECREF(result);
        return NULL;
    }
    return result;
}
