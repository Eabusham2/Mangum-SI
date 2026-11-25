# Agents and self-forking

Agents let a brain delegate tasks to saved copies of itself. Each child uses the same OmniCortex runtime and starts from its parent's saved state. The main brain receives the child's reply and tool results.

Open **Agents** beside the chat modes, or find the Agents card in **Settings → Memory & storage**.

## Enable agents

1. Turn on **Allow this brain to make agents**. It is off by default.
2. Set **Maximum simultaneous agents** to a whole number of at least one.
3. Review the displayed capacity and **Allocation estimate**.
4. Choose **Save agent settings**.

The maximum counts child agents, excluding the main brain. Children and their own descendants share the same family limit and allocation. Larger task lists can run in waves as slots become free.

The capacity estimate reserves space for the main brain, each child, working context, runtime overhead, storage spill and growth. It can change as the brain grows. If the estimate is unavailable, Omni holds new forks until it can establish their fit.

## Best Work for agents

By default, agents inherit the calling brain's **Best Work** preference and candidate budget.

Turn on **Allow main brain to choose agent Best Work** if you want the main brain to choose Best Work separately for each delegated task. This option is off by default. It controls how an agent works on a reply; the agent remains a copy of the same brain.

Tool permissions still apply to every child. Enabling agents does not grant additional file, web, shell or connected-account access.

## Adjust resources

Choose **Review allocation** to open the brain's memory and storage settings. You decide whether to increase the allocation; the button does not raise it automatically.

When the family approaches its available resources, Omni holds new forks and requests a pause at a supported saved boundary. Chat shows a resource notice. An external action already in progress may need to finish settling before the pause is acknowledged.

To continue, either:

- Lower the agent maximum or disable agents.
- Increase the allocation in **Memory & storage**.
- Move to a host with more resources if the main brain itself no longer fits.

Use **Resume** after making the adjustment. Omni checks the family's current fit before admitting work again. A normal **Load** cannot bypass an outstanding resource hold. Hosted brains use the server's RAM, GPU and storage settings.

## Saved work and settings

Each child has its own saved fork. Completed replies and tool results return to its caller. A child paused for resources retains its saved continuation where supported. Saved child brains are not automatically merged or deleted when their work finishes.

An active child's agent settings are managed by the main brain. Choose **Open main brain settings** from the child's panel to change them. If another window edits the policy while you are saving, refresh and review the current values before saving again.

Turning off self-forking does not remove **Duplicate** from Home. Duplication is a separate action you can perform yourself.

## Tool and API reference

`window.omni.agentForks` exposes the current family status, policy configuration, and resume controls. Status includes active agents, estimated capacity, allocation and pause reasons.

The saved settings are:

| Setting | Meaning |
| --- | --- |
| `agentForkEnabled` | Whether the brain may create agents |
| `agentMaxConcurrent` | Maximum active children across the family |
| `agentBranchOverrideEnabled` | Whether the main brain may choose a child's Best Work setting |

Policy saves include the current revision so a stale window cannot overwrite another edit. When the override is enabled, a delegated task may supply `bestWorkEnabled: true` or `false`.

The allocation estimate is a scheduling check. Actual memory and device admission still happens in the runtime; the estimate is not an OS-enforced hard memory ceiling.
