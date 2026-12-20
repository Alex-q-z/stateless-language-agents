"""The manager, outside Pumpkin, owns scoring."""

def finish(target: Target, submissions) -> dict[str, int]:
    """Return a completion marker. No worker has a submission grant.

    Args:
      target: unused final sandbox.
      submissions: agent role names and their empty submissions.

    Returns:
      Number of roles seen.
    """
    _ = target
    return {"roles": len(submissions)}
