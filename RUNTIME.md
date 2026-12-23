# LeadInfra runtime

The [LeadInfra simulator](https://huggingface.co/datasets/tianlezeng/LeadInfra) is built on Unreal Engine 4 (UE4) and CARLA. For data collection and closed-loop evaluation, the package includes a custom CARLA 0.9.16 server and its matching CPython 3.10 client for Linux x86-64. Use the server and wheel from the same revision.

## Install

Start at the repository root in a fresh Python 3.10 environment on Linux x86-64. Install GNU tar, zstd and an NVIDIA Vulkan driver. Allow about 7.2 GB for the download, 19 GB for extraction and at least 25 GB free for running episodes. Install into a new runtime directory. The final command replaces any CARLA client in the active Python environment.

```bash
set -e
python -m pip install -r requirements.txt "huggingface-hub==0.36.2"
revision=14bf2283594e40bdfc0fef717bd1739b1aea2689
hf download tianlezeng/LeadInfra --repo-type dataset --revision "$revision" --include "runtime/*" --local-dir downloads/leadinfra
(cd downloads/leadinfra/runtime && sha256sum -c SHA256SUMS)
test ! -e runtime/CARLA
mkdir -p runtime
tar --zstd -xf downloads/leadinfra/runtime/LeadInfra-CARLA-0.9.16-linux-x86_64.tar.zst -C runtime
python -m pip install --no-deps --force-reinstall downloads/leadinfra/runtime/carla-0.9.16-cp310-cp310-linux_x86_64.whl
```

For an offline installation, copy the matching archive, wheel and `SHA256SUMS` into `downloads/leadinfra/runtime/`. Run the commands beginning with the checksum check. Stop on any mismatch.

## Check the installation

```bash
test -x runtime/CARLA/CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping
python -c 'import carla; print(carla.__file__)'
python -m leadbench.tools.verify_suite
python -m infra.collect --output outputs/demo --port 2000
```

The suite check verifies 108 episode specifications and 41 routes without launching the simulator. Collection starts a server, records a pilot episode and writes aligned labels. Choose an unused RPC port with adjacent ports available and a fresh output directory for each run. The suite uses Town01 through Town07 and Town10HD, including optimized variants.

Set `CARLA_GRAPHICS_ADAPTER` to the Vulkan adapter index on multi-GPU machines. CUDA and Vulkan indices can differ. The runner supplies offscreen rendering, Epic quality, no sound and a fresh copy of the engine configuration. Keep the template unchanged.

For the learned policy, follow the [model setup](QUICKSTART.md#setup) and the [LeadBench evaluation guide](QUICKSTART.md#leadbench).

## SHA-256

| Artifact | Digest |
| --- | --- |
| LeadInfra-CARLA-0.9.16-linux-x86_64.tar.zst | `a4f19e09a5b6c133962dd19cdaa673fd7c5f4df263483078d0595fbd1cc283b6` |
| carla-0.9.16-cp310-cp310-linux_x86_64.whl | `961a7497c6fb10ae0927748def5dd9252aeb786074583913b967a83be266394a` |
| CarlaUE4-Linux-Shipping | `37672ae4bb5d42448540118b7c373e18ba06bf97d7a23724a552c9205446edd8` |
| libcarla native extension | `1fc5c146d1eff6332d45e27f664f8bc7fb6ffb4662d353ffe4333a8f95d9f6f5` |
| carla_engine.ini | `b46f9d03c82125fb10547bebd559be4746535a669c42b127d7f4abd9710e5749` |
| LeadBench-scenarios.zip | `58ddc2668cd6a0440e04adc5b9195641ac5fadd44edb989afdbf21e6992a3819` |
| leadvla_t1.pt | `50a9092b00739cd3f83f7c2e41df3242083f5abac44665bfb37b20de8bc01faa` |
