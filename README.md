# profile-commands

Claude Code custom commands for GPU performance analysis. Give it a command, get profiling results — fully automated.

## Commands

| Command | What It Does |
|---------|-------------|
| `/roofline <cmd>` | Profile CUDA kernels → interactive roofline model visualization |

Works with any program that launches CUDA kernels (compiled binaries, Python scripts, etc.). Also accepts existing `.ncu-rep` report files.

## Install

```bash
sudo ./install.sh
```

This installs the `/roofline` command into Claude Code and configures GPU profiling permissions.

## Usage

```
/roofline python train.py
/roofline ./my_cuda_app
/roofline path/to/report.ncu-rep
```

## License

MIT
