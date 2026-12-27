# Check Granite training and compression on one GPU

This experiment tests whether the pinned Granite weights can pass through LoRA training, merging, GPTQ compression and vLLM inference. It uses synthetic questions throughout. Three training steps and eight calibration prompts are enough to exercise the software paths. They cannot measure financial reasoning or compression quality.

**Status.** The CPU tests check which tokens contribute to the loss. GPU execution and compatibility between the two environments remain unverified.

## Before submission

Use a public HTTPS GitHub clone with the intended commit already pushed. Run these PowerShell commands in the repository root after installing the [CPU dependencies](../README.md#run-the-finqa-baseline-on-cpu). Enter a [Hugging Face token](https://huggingface.co/settings/tokens) with permission to run Jobs at the login prompt.

```powershell
$hf = ".\.venv\Scripts\hf.exe"
& $hf auth login
& $hf auth whoami
& $hf jobs hardware
```

Check [billing](https://huggingface.co/settings/billing) and the [current hourly rate](https://huggingface.co/docs/hub/en/jobs-pricing) for one 48 GB L40S. Allow for installation and weight downloads. The job has a one-hour timeout. The timeout limits runtime and does not guarantee a final bill.

## Submit one paid job

Run this block only when ready to spend credits. It streams the [Job](https://huggingface.co/docs/huggingface_hub/en/guides/jobs) logs to the terminal. The container receives the public repository URL and commit ID. It needs no Hub token for the public weights.

```powershell
$repo = git remote get-url origin
$rev = git rev-parse HEAD
if ($repo -cnotmatch '^https://github\.com/[\w.-]+/[\w.-]+$' -or $rev -notmatch '^[a-f0-9]{40}$') {
    throw 'Expected a public GitHub HTTPS remote and commit ID'
}
& $hf jobs run --flavor l40sx1 --timeout 1h -e "REPO=$repo" -e "REV=$rev" python:3.12-bookworm bash -c 'git clone $REPO /tmp/granite && cd /tmp/granite && git checkout --detach $REV && bash gpu/run.sh'
```

Keep the job ID. Use `hf jobs logs JOB_ID` to reconnect or `hf jobs cancel JOB_ID` to stop a running job. Closing the terminal may leave the job running.

## Read the logs

The [runner](run.sh) installs separate Python 3.12 environments because vLLM and LLM Compressor require different versions of compressed-tensors. Each [stage](smoke.py) releases GPU memory by exiting before the next starts.

| Stage | Evidence to inspect |
| --- | --- |
| base | BF16 vLLM generates a nonempty response to the sales question. |
| train | Each step reports finite loss and a finite, nonzero gradient norm. The adapter and merged model must reach cosine similarity of at least 0.999 on the final prompt token's logits. |
| merged | vLLM loads the saved BF16 checkpoint and answers the same question. |
| compress | GPTQ writes a W4A16 checkpoint with quantization metadata. |
| w4a16 | vLLM reloads the compressed weights and generates a nonempty answer. |

Compare the three completions with `subtract(52, 40)`. A nonempty response passes the loading check even if the arithmetic is wrong. Record the commit, GPU, stage durations, peak PyTorch allocations for training and compression, and any failures. The job stores checkpoints in the container under `outputs/gpu/`. It publishes no weights and retains no durable copy of the adapter.
