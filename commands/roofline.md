Generate an interactive roofline model visualization with real kernel data. Fully automated — profile, extract, plot, analyze.

All data must come from real measurements — NEVER fabricate numbers.

## Input: $ARGUMENTS

Classify `$ARGUMENTS` using these rules **in order** (first match wins):

1. **Empty** — blank or whitespace only → ask the user what to profile.
2. **`.ncu-rep` file** — ends with `.ncu-rep` and the file exists → skip to Step 2 to parse it directly.
3. **Source file (needs build/runner)** — `$ARGUMENTS` is a path to an existing source file:
   - **`.py`** → the command is `python $ARGUMENTS`
   - **`.cu`** → compile first: `nvcc -o _roofline_binary $ARGUMENTS -O2 2>&1`, then the command is `./_roofline_binary`. If compilation fails, read the error, fix obvious issues (e.g. add `-lcublas`, adjust `-arch`), and retry once. If it still fails, show the error and stop.
   - **`.cpp` / `.cc`** → compile: `nvcc -o _roofline_binary $ARGUMENTS -O2 -x cu 2>&1` (treat as CUDA), same retry logic as `.cu`.
   After resolving the command, continue to Step 0.
4. **Runnable command** — anything else (e.g. `python train.py`, `./my_app`, `make run && ./app`) → use as-is, continue to Step 0.

Any program that launches CUDA kernels works (compiled binaries, Python scripts, etc.).

## Step 0: Environment Setup

### 0a. Find ncu
```bash
which ncu || find ~/miniconda3 -name "ncu" -type f 2>/dev/null | head -1
```
If found but not in PATH → use its full path for all commands.
If not found → `conda install -c nvidia nsight-compute -y 2>/dev/null || pip install nsight-compute -q`

### 0b. Detect GPU
```bash
nvidia-smi --query-gpu=name --format=csv,noheader
```

## Step 1: Detect GPU and Determine Hardware Ceilings

Use the GPU name from nvidia-smi and look it up in the built-in table below.

### Built-in GPU Specs Table

| GPU                  | FP32 TFLOPS | FP16 Tensor TFLOPS (dense) | Mem BW GB/s |
|----------------------|-------------|---------------------------|-------------|
| H100 SXM             | 66.9        | 989.4                     | 3350        |
| H100 PCIe            | 51.2        | 756.5                     | 2000        |
| H200 SXM             | 66.9        | 989.4                     | 4800        |
| A100 SXM 80GB        | 19.5        | 312                       | 2039        |
| A100 PCIe 80GB       | 19.5        | 312                       | 2039        |
| L40S                 | 91.6        | 733                       | 864         |
| L4                   | 30.3        | 242                       | 300         |
| T4                   | 8.1         | 65                        | 300         |
| V100 SXM2            | 15.7        | 125                       | 900         |
| V100 PCIe            | 14.0        | 112                       | 900         |
| RTX 5090             | 104.8       | 209.5                     | 1792        |
| RTX 5080             | 55.0        | 110.0                     | 960         |
| RTX 4090             | 82.6        | 330.3                     | 1008        |
| RTX 4080 SUPER       | 52.0        | 208.0                     | 736         |
| RTX 4080             | 48.7        | 194.9                     | 717         |
| RTX 4070 Ti SUPER    | 44.1        | 176.4                     | 672         |
| RTX 4070 Ti          | 40.1        | 160.4                     | 504         |
| RTX 4070             | 29.1        | 116.6                     | 504         |
| RTX 4060 Ti          | 22.1        | 88.2                      | 288         |
| RTX 3090             | 35.6        | 142                       | 936         |
| RTX 3080             | 29.8        | 119                       | 760         |
| RTX 3070             | 20.3        | 81.3                      | 448         |
| RTX 3060             | 12.7        | 51.0                      | 360         |

**If the detected GPU is NOT in this table**, fall back to a web search to find official specs for:
- **Peak FP32 TFLOPS**
- **Peak FP16 Tensor TFLOPS** (dense, NOT sparse)
- **Peak memory bandwidth (GB/s)**

Convert TFLOPS to GFLOPS (multiply by 1000) for all calculations.

Ridge point = peak_compute_gflops / peak_bandwidth_gbs (FLOP/byte).

**FP64 note**: If FP64 FLOPs dominate for a kernel (more FP64 FLOPs than FP32+FP16 combined), also compute an FP64 roofline ceiling. FP64 peak is typically FP32_peak / 2 for consumer GPUs (RTX series) and FP32_peak / 64 for most datacenter GPUs (A100/H100 are exceptions — look up the real FP64 spec).

## Step 2: Profile with ncu

If command:
```bash
ncu --set full --csv --target-processes all <command> 2>ncu_stderr.log
```
Fallback if `--set full` fails: `ncu --set basic --csv <command> 2>ncu_stderr.log`

If `.ncu-rep` file:
```bash
ncu --import <file.ncu-rep> --csv --page raw 2>/dev/null
```

**If ncu fails with permission errors** (empty output, `ERR_NVGPUCTRPERM`, or "permission denied" in stderr):
Automatically retry with `sudo`:
```bash
sudo ncu --set full --csv --target-processes all <command> 2>ncu_stderr.log
```
This works because `install.sh` configures passwordless sudo for ncu. If sudo also fails or prompts for a password, tell the user:
> **Run `sudo ./install.sh` once to set up GPU profiling permissions, then retry.**

## Step 3: Extract Kernel Data Points

From CSV output, per unique kernel:

1. **Kernel name** from `Kernel Name` column
2. **Duration** from `gpu__time_duration.sum`
3. **FP32 FLOPs**: `fadd + fmul + ffma*2` (smsp prefix)
4. **FP64 FLOPs**: `dadd + dmul + dfma*2`
5. **FP16 FLOPs**: `hadd + hmul + hfma*2`
6. **DRAM bytes**: `dram__bytes_read.sum + dram__bytes_write.sum`

Compute: `AI = total_flops / dram_bytes`, `achieved_gflops = total_flops / duration_s / 1e9`.

Determine `flop_type` per kernel:
- If FP16 FLOPs dominate → `"FP16"`
- If FP64 FLOPs dominate → `"FP64"`
- Otherwise → `"FP32"`

### Edge cases
- **Kernels with 0 FLOPs** (e.g., memset, memcpy, transpose): These are memory-only operations. Still include them — set `AI = 0.001` (a very small value so they appear on the left edge of the log-log plot) and `achieved_gflops = 0.001`. Label them as `"MEM-ONLY"` in the flop_type.
- **Kernels with 0 DRAM bytes**: Skip these entirely — they likely didn't execute meaningfully.

## Step 4: Generate the Visualization

Write a self-contained HTML file (`roofline.html`) using Plotly.js. The file must have placeholder variables at the top of a `<script>` block that you fill in with real data from Steps 1-3.

### HTML Template

Write the following HTML file, replacing ALL placeholder values with real measured data:

```html
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Roofline Model</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body {
    background: #0a0a0a;
    color: #e0e0e0;
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    padding: 24px;
    min-height: 100vh;
  }
  .card {
    background: #161616;
    border: 1px solid #2a2a2a;
    border-radius: 12px;
    padding: 24px;
    margin-bottom: 20px;
  }
  h1 {
    font-size: 1.6em;
    font-weight: 600;
    margin-bottom: 4px;
    color: #ffffff;
  }
  .subtitle {
    color: #888888;
    font-size: 0.95em;
    margin-bottom: 20px;
  }
  .specs-row {
    display: flex;
    gap: 32px;
    flex-wrap: wrap;
    margin-bottom: 8px;
  }
  .spec-item {
    display: flex;
    flex-direction: column;
  }
  .spec-label {
    font-size: 0.75em;
    color: #666666;
    text-transform: uppercase;
    letter-spacing: 0.5px;
  }
  .spec-value {
    font-size: 1.3em;
    font-weight: 600;
    color: #d0d0d0;
  }
  #roofline-chart {
    width: 100%;
    height: 520px;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.9em;
  }
  th {
    text-align: left;
    padding: 10px 12px;
    border-bottom: 2px solid #2a2a2a;
    color: #888888;
    font-weight: 600;
    font-size: 0.8em;
    text-transform: uppercase;
    letter-spacing: 0.5px;
  }
  td {
    padding: 10px 12px;
    border-bottom: 1px solid #1f1f1f;
  }
  tr:hover td {
    background: #222222;
  }
  .tag {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 999px;
    font-size: 0.8em;
    font-weight: 600;
  }
  .tag-mem { background: #1a3a2a; color: #4ade80; }
  .tag-compute { background: #3a1a1a; color: #f87171; }
  .tag-latency { background: #3a3a1a; color: #facc15; }
  .tag-memonly { background: #1a2a2a; color: #60a5fa; }
  .recs {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 16px;
  }
  .rec-card {
    background: #121212;
    border: 1px solid #2a2a2a;
    border-radius: 8px;
    padding: 16px;
  }
  .rec-card h3 {
    font-size: 0.95em;
    margin-bottom: 8px;
  }
  .rec-card ul {
    padding-left: 18px;
    color: #aaaaaa;
    font-size: 0.88em;
    line-height: 1.6;
  }
</style>
</head>
<body>

<!-- ============================================================
     DATA SECTION — Fill in all values from profiling results
     ============================================================ -->
<script>
// --- GPU Specs (from Step 1) ---
const GPU_NAME = "PLACEHOLDER";       // e.g. "NVIDIA RTX 4090"
const PEAK_FP32 = 0;                  // GFLOP/s (TFLOPS * 1000)
const PEAK_FP16 = 0;                  // GFLOP/s (TFLOPS * 1000)
const PEAK_BW = 0;                    // GB/s
// Uncomment if FP64 roofline is needed:
// const PEAK_FP64 = 0;              // GFLOP/s

// --- Kernel Data (from Step 3) ---
// Each kernel: { name, ai, gflops, flop_type }
//   name:      short kernel name (demangled, truncated if long)
//   ai:        arithmetic intensity in FLOP/byte
//   gflops:    achieved GFLOP/s
//   flop_type: "FP32", "FP16", "FP64", or "MEM-ONLY"
const KERNELS = [
  // { name: "gemm_fp16", ai: 45.2, gflops: 28500, flop_type: "FP16" },
  // { name: "elementwise_add", ai: 0.25, gflops: 230, flop_type: "FP32" },
];
</script>

<script>
// ================================================================
// ROOFLINE LOGIC — Do NOT modify below this line
// ================================================================

// Ridge points
const RIDGE_FP32 = PEAK_FP32 / PEAK_BW;
const RIDGE_FP16 = PEAK_FP16 / PEAK_BW;

// Build roofline boundary traces
const aiMin = 0.001;
const aiMax = Math.max(RIDGE_FP16 * 100, 10000);

function rooflineGflops(ai, peakCompute) {
  const memBound = ai * PEAK_BW;
  return Math.min(memBound, peakCompute);
}

// X values for smooth roofline curves
const xVals = [];
for (let e = Math.log10(aiMin); e <= Math.log10(aiMax); e += 0.02) {
  xVals.push(Math.pow(10, e));
}

// Memory bandwidth line (shared slope)
const bwLine = {
  x: [aiMin, Math.max(RIDGE_FP32, RIDGE_FP16), aiMax],
  y: [aiMin * PEAK_BW, Math.max(PEAK_FP32, PEAK_FP16), Math.max(PEAK_FP32, PEAK_FP16)],
  mode: 'lines',
  line: { color: 'rgba(100,100,100,0.3)', width: 1, dash: 'dot' },
  showlegend: false,
  hoverinfo: 'skip'
};

// FP32 roofline
const fp32Roof = {
  x: xVals,
  y: xVals.map(ai => rooflineGflops(ai, PEAK_FP32)),
  mode: 'lines',
  name: `FP32 Roofline (${(PEAK_FP32/1000).toFixed(1)} TFLOP/s)`,
  line: { color: '#f87171', width: 2.5 },
  hoverinfo: 'skip'
};

// FP16 roofline
const fp16Roof = {
  x: xVals,
  y: xVals.map(ai => rooflineGflops(ai, PEAK_FP16)),
  mode: 'lines',
  name: `FP16 Roofline (${(PEAK_FP16/1000).toFixed(1)} TFLOP/s)`,
  line: { color: '#818cf8', width: 2.5 },
  hoverinfo: 'skip'
};

// Memory BW slope label
const bwSlope = {
  x: xVals.filter(ai => ai * PEAK_BW < PEAK_FP32 * 0.8),
  y: xVals.filter(ai => ai * PEAK_BW < PEAK_FP32 * 0.8).map(ai => ai * PEAK_BW),
  mode: 'lines',
  name: `Mem BW (${PEAK_BW} GB/s)`,
  line: { color: '#4ade80', width: 2.5 },
  hoverinfo: 'skip'
};

// Ridge point markers
const ridgeMarkers = {
  x: [RIDGE_FP32, RIDGE_FP16],
  y: [PEAK_FP32, PEAK_FP16],
  mode: 'markers',
  name: 'Ridge Points',
  marker: { size: 10, symbol: 'diamond', color: '#facc15', line: { color: '#ffffff', width: 1 } },
  hovertemplate: '%{text}<extra></extra>',
  text: [
    `FP32 Ridge: AI=${RIDGE_FP32.toFixed(2)} FLOP/B`,
    `FP16 Ridge: AI=${RIDGE_FP16.toFixed(2)} FLOP/B`
  ]
};

// Color by bottleneck type
function getColor(flopType) {
  if (flopType === 'FP16') return '#818cf8';
  if (flopType === 'FP64') return '#c084fc';
  if (flopType === 'MEM-ONLY') return '#60a5fa';
  return '#f87171';
}

function getPeak(flopType) {
  if (flopType === 'FP16') return PEAK_FP16;
  if (flopType === 'FP64') return typeof PEAK_FP64 !== 'undefined' ? PEAK_FP64 : PEAK_FP32;
  return PEAK_FP32;
}

function getBottleneck(kernel) {
  const peak = getPeak(kernel.flop_type);
  const ridge = peak / PEAK_BW;
  const roofVal = rooflineGflops(kernel.ai, peak);
  const pctPeak = (kernel.gflops / roofVal) * 100;
  if (kernel.flop_type === 'MEM-ONLY') return 'Memory-only';
  if (pctPeak < 20) return 'Latency-bound';
  if (kernel.ai < ridge) return 'Memory-bound';
  return 'Compute-bound';
}

// Kernel data points
const kernelTrace = {
  x: KERNELS.map(k => k.ai),
  y: KERNELS.map(k => k.gflops),
  mode: 'markers+text',
  name: 'Kernels',
  marker: {
    size: 12,
    color: KERNELS.map(k => getColor(k.flop_type)),
    line: { color: '#ffffff', width: 1 }
  },
  text: KERNELS.map(k => k.name),
  textposition: 'top center',
  textfont: { size: 10, color: '#cccccc' },
  hovertemplate: KERNELS.map(k => {
    const peak = getPeak(k.flop_type);
    const roofVal = rooflineGflops(k.ai, peak);
    const pct = (k.gflops / roofVal * 100).toFixed(1);
    const bottleneck = getBottleneck(k);
    return `<b>${k.name}</b><br>` +
           `AI: ${k.ai.toFixed(3)} FLOP/B<br>` +
           `Achieved: ${k.gflops.toFixed(1)} GFLOP/s<br>` +
           `${pct}% of roofline<br>` +
           `Type: ${k.flop_type}<br>` +
           `Bottleneck: ${bottleneck}<extra></extra>`;
  }),
  showlegend: false
};

// Gap lines (vertical lines from point to roofline)
const gapLines = [];
KERNELS.forEach(k => {
  const peak = getPeak(k.flop_type);
  const roofVal = rooflineGflops(k.ai, peak);
  if (k.gflops < roofVal * 0.95) {
    gapLines.push({
      x: [k.ai, k.ai],
      y: [k.gflops, roofVal],
      mode: 'lines',
      line: { color: 'rgba(255,255,255,0.15)', width: 1, dash: 'dot' },
      showlegend: false,
      hoverinfo: 'skip'
    });
  }
});

// Layout
const layout = {
  paper_bgcolor: '#161616',
  plot_bgcolor: '#121212',
  font: { color: '#e0e0e0', family: 'Segoe UI, system-ui, sans-serif' },
  xaxis: {
    title: { text: 'Arithmetic Intensity (FLOP/byte)', font: { size: 13 } },
    type: 'log',
    gridcolor: '#2a2a2a',
    gridwidth: 1,
    zerolinecolor: '#2a2a2a',
    range: [Math.log10(aiMin), Math.log10(aiMax)],
    dtick: 1
  },
  yaxis: {
    title: { text: 'Performance (GFLOP/s)', font: { size: 13 } },
    type: 'log',
    gridcolor: '#2a2a2a',
    gridwidth: 1,
    zerolinecolor: '#2a2a2a'
  },
  legend: {
    x: 0.01, y: 0.99,
    bgcolor: 'rgba(10,10,10,0.8)',
    bordercolor: '#2a2a2a',
    borderwidth: 1,
    font: { size: 11 }
  },
  margin: { l: 70, r: 30, t: 20, b: 60 },
  hovermode: 'closest'
};

const config = { responsive: true, displayModeBar: true, modeBarButtonsToRemove: ['lasso2d', 'select2d'] };

// Render on load
document.addEventListener('DOMContentLoaded', () => {
  const traces = [bwSlope, fp32Roof, fp16Roof, ridgeMarkers, kernelTrace, ...gapLines];
  Plotly.newPlot('roofline-chart', traces, layout, config);
  buildTable();
  buildRecs();
});

// Summary table
function buildTable() {
  const tbody = document.getElementById('kernel-table-body');
  KERNELS.forEach(k => {
    const peak = getPeak(k.flop_type);
    const roofVal = rooflineGflops(k.ai, peak);
    const pct = (k.gflops / roofVal * 100).toFixed(1);
    const bottleneck = getBottleneck(k);
    let tagClass = 'tag-mem';
    if (bottleneck === 'Compute-bound') tagClass = 'tag-compute';
    else if (bottleneck === 'Latency-bound') tagClass = 'tag-latency';
    else if (bottleneck === 'Memory-only') tagClass = 'tag-memonly';
    const row = document.createElement('tr');
    row.innerHTML = `
      <td>${k.name}</td>
      <td>${k.flop_type}</td>
      <td>${k.ai.toFixed(3)}</td>
      <td>${k.gflops.toFixed(1)}</td>
      <td>${pct}%</td>
      <td><span class="tag ${tagClass}">${bottleneck}</span></td>
    `;
    tbody.appendChild(row);
  });
}

// Recommendations
function buildRecs() {
  const container = document.getElementById('recs-container');
  const bottlenecks = {};
  KERNELS.forEach(k => {
    const b = getBottleneck(k);
    if (!bottlenecks[b]) bottlenecks[b] = [];
    bottlenecks[b].push(k.name);
  });
  const advice = {
    'Memory-bound': {
      color: '#4ade80',
      tips: [
        'Fuse adjacent kernels to reduce memory round-trips',
        'Use tiling / shared memory to improve data reuse',
        'Consider quantization (FP32 -> FP16/BF16/INT8) to halve memory traffic',
        'Check for redundant loads/stores; use in-place operations where possible'
      ]
    },
    'Compute-bound': {
      color: '#f87171',
      tips: [
        'Use lower precision (FP16 / BF16 / INT8) with Tensor Cores',
        'Look for algorithmic improvements (e.g., Flash Attention)',
        'Consider restructuring to use cuBLAS/cuDNN optimized routines',
        'Check Tensor Core utilization — are shapes aligned to tile sizes?'
      ]
    },
    'Latency-bound': {
      color: '#facc15',
      tips: [
        'Check GPU occupancy — increase block size or register usage',
        'Reduce kernel launch overhead — batch small kernels via CUDA Graphs',
        'Look for warp divergence or uncoalesced memory access',
        'Profile with ncu --set full to check stall reasons'
      ]
    },
    'Memory-only': {
      color: '#60a5fa',
      tips: [
        'These are data movement ops (memset, memcpy, transpose)',
        'Check if they can be fused into adjacent compute kernels',
        'For transposes, consider using shared-memory tiled transpose kernels',
        'If these dominate runtime, the workload may be memory-layout bound'
      ]
    }
  };
  for (const [bType, kernels] of Object.entries(bottlenecks)) {
    const info = advice[bType] || { color: '#888', tips: ['Profile further for specific recommendations.'] };
    const div = document.createElement('div');
    div.className = 'rec-card';
    div.innerHTML = `
      <h3 style="color:${info.color}">${bType} (${kernels.length} kernel${kernels.length > 1 ? 's' : ''})</h3>
      <ul>${info.tips.map(t => `<li>${t}</li>`).join('')}</ul>
    `;
    container.appendChild(div);
  }
}
</script>

<!-- Header -->
<div class="card">
  <h1 id="gpu-title">Roofline Model</h1>
  <div class="subtitle" id="gpu-subtitle">GPU Performance Analysis</div>
  <div class="specs-row">
    <div class="spec-item">
      <span class="spec-label">FP32 Peak</span>
      <span class="spec-value" id="spec-fp32"></span>
    </div>
    <div class="spec-item">
      <span class="spec-label">FP16 Peak</span>
      <span class="spec-value" id="spec-fp16"></span>
    </div>
    <div class="spec-item">
      <span class="spec-label">Memory BW</span>
      <span class="spec-value" id="spec-bw"></span>
    </div>
    <div class="spec-item">
      <span class="spec-label">FP32 Ridge</span>
      <span class="spec-value" id="spec-ridge32"></span>
    </div>
    <div class="spec-item">
      <span class="spec-label">FP16 Ridge</span>
      <span class="spec-value" id="spec-ridge16"></span>
    </div>
  </div>
  <script>
    document.getElementById('gpu-title').textContent = GPU_NAME + ' — Roofline Model';
    document.getElementById('gpu-subtitle').textContent = `${KERNELS.length} kernel${KERNELS.length !== 1 ? 's' : ''} profiled`;
    document.getElementById('spec-fp32').textContent = (PEAK_FP32/1000).toFixed(1) + ' TFLOP/s';
    document.getElementById('spec-fp16').textContent = (PEAK_FP16/1000).toFixed(1) + ' TFLOP/s';
    document.getElementById('spec-bw').textContent = PEAK_BW + ' GB/s';
    document.getElementById('spec-ridge32').textContent = (PEAK_FP32/PEAK_BW).toFixed(2) + ' FLOP/B';
    document.getElementById('spec-ridge16').textContent = (PEAK_FP16/PEAK_BW).toFixed(2) + ' FLOP/B';
  </script>
</div>

<!-- Chart -->
<div class="card">
  <div id="roofline-chart"></div>
</div>

<!-- Summary Table -->
<div class="card">
  <h2 style="font-size:1.1em; margin-bottom:12px; color:#ffffff;">Kernel Summary</h2>
  <div style="overflow-x:auto;">
    <table>
      <thead>
        <tr>
          <th>Kernel</th>
          <th>Precision</th>
          <th>AI (FLOP/B)</th>
          <th>GFLOP/s</th>
          <th>% of Roofline</th>
          <th>Bottleneck</th>
        </tr>
      </thead>
      <tbody id="kernel-table-body"></tbody>
    </table>
  </div>
</div>

<!-- Recommendations -->
<div class="card">
  <h2 style="font-size:1.1em; margin-bottom:12px; color:#ffffff;">Optimization Recommendations</h2>
  <div class="recs" id="recs-container"></div>
</div>

</body>
</html>
```

Fill in the DATA SECTION at the top of the `<script>` block:
- Set `GPU_NAME` to the detected GPU name
- Set `PEAK_FP32`, `PEAK_FP16`, `PEAK_BW` from Step 1 (convert TFLOPS to GFLOPS by multiplying by 1000)
- Populate the `KERNELS` array with one entry per unique kernel from Step 3

Save the file as `roofline.html` in the current working directory.

## Step 5: Open and Interpret

Open the HTML file in the user's default browser:
```bash
# Linux
xdg-open roofline.html 2>/dev/null &
# macOS
open roofline.html 2>/dev/null &
```

Tell the user: **"Open roofline.html in your browser to see the interactive chart."**

Then provide a text summary:

| Kernel | AI (FLOP/B) | GFLOP/s | Precision | % of Roofline | Bottleneck |
|--------|-------------|---------|-----------|---------------|------------|

With analysis:
- **Memory-bound** (left of ridge): reduce memory traffic (op fusion, tiling, quantization)
- **Compute-bound** (right of ridge): lower precision, algorithmic changes, Tensor Cores
- Far from roofline: likely **latency-bound** — check occupancy, launch overhead
- **Memory-only ops**: check if they can be fused into adjacent compute kernels

## Rules
- NEVER invent numbers. All values from nvidia-smi, ncu, or the built-in GPU specs table (verified public specs).
- Save visualization as `roofline.html` in the current directory.
- If profiling fails, show the error and suggest fixes.
- If the GPU is not in the built-in table, use web search to find official specs before proceeding.
- All kernel data must come from real ncu measurements — never fabricate FLOP counts or bandwidth numbers.
