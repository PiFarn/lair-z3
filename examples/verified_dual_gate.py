def check_guard(sync_ok: bool, metric: float, limit: float) -> str:
    if not sync_ok:
        return 'BLOCK_SYNC'
    if metric <= limit:
        return 'ALLOW_STAGE'
    else:
        return 'BLOCK_LIMIT'

def execute_stage(sync_ok: bool, metric: float, limit: float) -> str:
    if not sync_ok:
        return 'BLOCK_SYNC'
    if metric <= limit:
        # Simulate executing the stage
        return 'ALLOW_STAGE'
    else:
        return 'BLOCK_LIMIT'
