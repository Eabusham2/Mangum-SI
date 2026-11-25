# Built-in NPUs and APU graphics

The existing device cards and RAM/context controls stay the same. Compatible
integrated hardware appears in those cards when its installed runtime can
identify it. The CPU, brain, packed parameter formats and ordinary learning
remain the same; these are optional co-processors, not replacement models.

## Built-in CPU NPUs

Omni has stateless graph adapters for **Intel AI Boost** through OpenVINO,
**AMD Ryzen AI** through ONNX Runtime's Vitis AI provider, and **Qualcomm
Hexagon** through its QNN HTP provider. Install the appropriate vendor driver
and compatible runtime in the selected Omni worker environment. An ordinary
CPU-only ONNX Runtime installation does not include those vendor providers.

Use the existing device measurement action to check an installed NPU. Ordinary
discovery does not compile graphs. The device becomes usable only after an
admitted, NPU-only numeric check succeeds. Missing drivers, unsupported graph
operations or CPU-only execution do not count as successful NPU support.

Enable the device through its existing card to offer it to Standard's integer
projection selector. **Automatic offload requires a bit-exact win including
transfers.** If the selector declines, Standard keeps the ordinary CPU path. The original
packed signs/strength bytes stay in the CPU-owned brain; only small runtime
digit tiles go to the device. Digit decomposition preserves exact integer
results even where the hardware computes those small tiles in FP16/BF16.
No full floating-point weight copy, exported model or new learned module is
created. CPU fallback inside the vendor graph is disabled.

CPU RAM remains required. NPUs share its existing budget and do not add VRAM
or expand the context limit. Compilation and each projection need the existing
RAM/device admission. Stop is checked between graph calls; a vendor's single
inference call cannot be interrupted in its middle. Runtime sessions are owned
and retired separately for each brain/resource owner.

These adapters do **not** move the whole brain or training to the NPU.
The [cooperative projection dispatcher](cooperative-projection.md) can compare
eligible CPU/GPU/NPU split routes and use a measured faster plan, rather than
forcing every enabled device into every projection.
Gradients, Basic and Ultra keep their existing execution paths. With no graph
NPU selected, Standard keeps its original projection path. Offload is not a
guaranteed speed improvement: small graphs and digit decomposition can cost
more than CPU execution. Physical hardware and performance need a separate
test on the actual device.

## APU / integrated graphics

On a compatible ROCm worker, AMD APU graphics use PyTorch's existing `cuda`
interface. Omni checks the actual integrated-device property or HIP runtime
attribute; it does not infer shared memory just from a marketing name. A
verified integrated GPU is grouped with **System RAM**, with its runtime
addressable carve-out retained as a ceiling inside that pool. It is never
added to system RAM as a second independent capacity.

The same existing GPU execution and explicitly reviewed fallback routes apply;
APU detection does not invent a new native packed kernel or qualify unavailable
GPU arithmetic. Compatible GPU drivers and a matching ROCm worker remain
necessary. Discrete GPUs and established CPU/Metal allocations are unchanged.

## Runtime references

- [Intel OpenVINO NPU device](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/npu-device.html)
- [AMD Ryzen AI runtime](https://ryzenai.docs.amd.com/en/latest/)
- [ONNX Runtime QNN provider](https://onnxruntime.ai/docs/execution-providers/QNN-ExecutionProvider.html)
- [ROCm integrated-device attribute](https://rocm.docs.amd.com/projects/hip-python/en/docs-6.2.4/python_api/cudart.html)

For remote TPUs see [Google Cloud TPU hosting](google-cloud-tpu.md).
