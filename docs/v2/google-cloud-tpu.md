# Google Cloud TPU hosting

Run the same Omni application and brain on an existing **single-host Compute
Engine TPU VM**, then connect through the normal server-hosting controls.
This add-on does not change RCC controls, pool your laptop's memory with a cloud
machine, replace the brain with a hosted model, or provision a paid resource.

The host uses Omni's TorchTPU worker setup and existing device-specific packed
arithmetic checks. A TPU label alone is not proof that every operation or brain
architecture works on that device. Unsupported native operations remain
unavailable rather than silently becoming CPU execution.

## Before starting

- Have an existing, running Compute Engine TPU VM, a non-root SSH account, and
  Google Cloud CLI access to that VM. This helper never creates, resizes,
  deletes or stops cloud instances, and never changes firewall rules.
- Install the same Omni version on the server. Use persistent storage for its
  normal app data and brains. Provide the real installed executable's absolute
  path, not a writable shared file or symlink.
- Use a dedicated non-root account and close any other Omni application in that
  account before `serve`, so its normal single-instance lock cannot redirect
  this launch to an already-running local session.
- Install `python3` and, for a headless host, `xvfb`. Keep Electron's sandbox
  enabled. The app's existing TPU setup manages its compatible optional worker
  dependencies; the cloud TPU assignment and host drivers must already work.
- Use one host at a time with this helper. Multi-host TPU slice orchestration
  and whole-brain distributed sharding are not added by it.

Google's current [Compute Engine TPU resource
guide](https://docs.cloud.google.com/tpu/docs/tpus-in-compute-engine) distinguishes
these VMs from legacy Cloud TPU API resources. New PyTorch workloads use
[TorchTPU](https://docs.cloud.google.com/tpu/docs/pytorch-on-tpu), not a separate
PyTorch/XLA model.

## Prepare a private server connection

The source checkout contains `scripts/google-cloud-tpu-host.py`. Installed
distributions may include the same helper under `tools/`. It uses only Python's
standard library locally. Substitute your existing project, zone, instance,
remote account path and installed app path:

```sh
python3 scripts/google-cloud-tpu-host.py \
  --project=my-project --zone=us-central1-a --instance=my-tpu-host \
  --state-dir=/home/you/.local/share/omni-tpu-host \
  --remote-app=/opt/omni/omni-agi-studio
```

This prints a plan only. Add **`--apply`** to run that preparation. It creates
an owned private token directory and a random bearer token on the remote VM.
Repeating preparation preserves the existing token. No brain or application is
started by preparation.

All actions default to plans without `--apply`. The helper uses SSH through
IAP by default. Use `--transport=internal` for an existing private-network
route, or `--transport=external` when you deliberately use the VM's external SSH
route. It never opens a public app port. Google Cloud's existing SSH/IAP setup
and IAM permissions still apply; see the [gcloud SSH
reference](https://docs.cloud.google.com/sdk/gcloud/reference/compute/ssh).

## Inspect, start and tunnel

Optional metadata-only inspection reports visible TPU PCI candidates and the
installed TorchTPU package version. It does not execute a tensor or claim
hardware qualification:

```sh
python3 scripts/google-cloud-tpu-host.py \
  --project=my-project --zone=us-central1-a --instance=my-tpu-host \
  --state-dir=/home/you/.local/share/omni-tpu-host --action=inspect --apply
```

Start Omni's authenticated loopback host in one terminal:

```sh
python3 scripts/google-cloud-tpu-host.py \
  --project=my-project --zone=us-central1-a --instance=my-tpu-host \
  --state-dir=/home/you/.local/share/omni-tpu-host \
  --remote-app=/opt/omni/omni-agi-studio --action=serve --apply
```

This selects the existing dedicated TPU worker setup. Conflicting explicit
Python or device overrides are refused, not overwritten. A headless host uses
`xvfb-run -a`; use `--no-virtual-display` only with a working display. Do not add
`--no-sandbox`.

In another terminal, keep a private loopback tunnel running:

```sh
python3 scripts/google-cloud-tpu-host.py \
  --project=my-project --zone=us-central1-a --instance=my-tpu-host \
  --state-dir=/home/you/.local/share/omni-tpu-host --action=tunnel --apply
```

Use `--local-port` and `--remote-port` if port 7820 is occupied. The remote port
must match between `serve` and `tunnel`. No SSH command contains the bearer
token, and no action prints it.

## Enter the token and use the existing controls

On a POSIX desktop, create a private local directory outside any repository
and retrieve the token into a **new** file there:

```sh
install -d -m 700 /absolute/private/omni-cloud
python3 scripts/google-cloud-tpu-host.py \
  --project=my-project --zone=us-central1-a --instance=my-tpu-host \
  --state-dir=/home/you/.local/share/omni-tpu-host --action=token \
  --token-output=/absolute/private/omni-cloud/token --apply
```

The token export refuses existing files, links, and nonprivate directories.
Read the saved file privately and paste it into Studio's normal **Server
connection settings → Access token** field. Do not put the token in shell
arguments, shared logs or source control. Windows token export is intentionally
refused because this helper cannot establish a private Windows ACL; retrieve
the remote token using your existing secure credential workflow instead.

Use `http://127.0.0.1:7820` (or your chosen local tunnel port) as the existing
**Server address**, then **Check connection**. Continue setup on that server or
copy an unloaded brain using the existing per-brain handoff. The server's TPU
and memory information appears through the same RCC controls as other hosted
devices. Your local brain and local allocations stay unchanged.

## Stop and reconnect

`serve` and `tunnel` are foreground SSH sessions. Ctrl+C stops the helper's own
SSH process group, not arbitrary host processes. An interrupted SSH session is
not a guarantee that the remote app or previously started work has stopped.
Reconnect and check the host; use Omni's normal Stop/shutdown controls when
needed. The helper does not manage cloud billing. Stop or release your rental
through Google Cloud yourself when you are finished.

For transfers, permissions, reconnect behavior and server data, see
[Run a brain on a server](remote-hosting.md).
