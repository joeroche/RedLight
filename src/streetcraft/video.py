"""Post-hoc Sim v2 cinema. Witness receipts and compatibility entry points."""
import math

import mujoco
import numpy as np

from streetcraft import v2_contract as c
from streetcraft.scene_builder import build_v2_scene_xml


def validate_duration(duration_s):
    # HARD LIMIT: requested 60 s maximum, including explicit overrides; drop when: requirement changes.
    if not math.isfinite(duration_s) or not 0. < duration_s <= c.MAX_EPISODE_SECONDS:
        raise ValueError('duration_s must be finite and in (0, 60.0]')
    return duration_s


def hazard_peaks(archive):
    """Measure public rollout peaks, including absent hazards as explicit fake-outs."""
    with np.load(archive, allow_pickle=False) as z:
        model = mujoco.MjModel.from_xml_string(build_v2_scene_xml())
        def xy(name):
            q = model.jnt_qposadr[model.joint(name+'_free').id]
            return z['qpos'][:, q:q+2]
        ego = xy('ego')
        times = z['time_100hz']
        result = {}
        for label, names in (('intersection_runner', ('runner', 'runner2')),
                             ('van_blind_spot', ('kid_0', 'dad')),
                             ('cyclist_cut_in', ('cyc_0', 'cyc_1'))):
            candidates = []
            reveals = {}
            for name in names:
                p = xy(name)
                dx = p[:, 0]-ego[:, 0]-2.2
                if label == 'intersection_runner':
                    eligible = (ego[:, 0] < 40) & (abs(p[:, 1]+1.8) < 5)
                    score = abs(dx)+2*abs(p[:, 1]+1.8)
                    present = bool(eligible.any())
                elif label == 'van_blind_spot':
                    entry = np.flatnonzero(p[:, 1] > -3.3)
                    if len(entry):
                        i = int(entry[0])
                        reveals[name] = dict(time_s=float(times[i]), ahead_of_bumper_m=float(dx[i]),
                                             ego_x=float(ego[i, 0]))
                    eligible = (dx > 0) & (dx < 30) & (p[:, 1] > -4.5)
                    score = abs(dx)+2*abs(p[:, 1]+1.8)
                    present = bool(len(entry))
                else:
                    eligible = (dx > 0) & (dx < 35) & (ego[:, 0] > 59)
                    score = 4*abs(p[:, 1]+1.8)+.1*dx
                    present = bool(np.any(eligible & (p[:, 1] > -3.3)))
                ids = np.flatnonzero(eligible)
                if len(ids):
                    i = int(ids[np.argmin(score[ids])])
                    candidates.append((float(score[i]), i, name, present))
            if candidates:
                _, i, name, present = min(candidates)
            else:
                i = int(np.argmin(abs(ego[:, 0]-(45 if label=='van_blind_spot' else 72))))
                name, present = names[0], False
            if label == 'van_blind_spot' and 'dad' in reveals:
                i = int(np.searchsorted(times, reveals['dad']['time_s']))
                name, present = 'dad', True
            result[label] = dict(index=i, time_s=float(times[i]), actor=name,
                                 hazard_present=present, reveals=reveals)
        return result


def render_archive(
    archive, output_prefix, duration_s=60., fps=10, width=640, height=360, *, checkpoint=None, audio=True, mode="fast"
):
    """Preserve the two-view witness receipt, contact sheets and 1080p peak frames."""
    try:
        from streetcraft.cinema import render_legacy
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("Cinema rendering requires [viz] extras: pip install 'RedLight[viz]'") from exc
    return render_legacy(archive, output_prefix, duration_s, fps, width, height, audio, checkpoint, mode=mode)


def main(argv=None):
    try:
        from streetcraft.cinema import main as cinema_main
    except ModuleNotFoundError as exc:
        raise SystemExit("Cinema rendering requires [viz] extras: pip install 'RedLight[viz]'") from exc
    return cinema_main(argv)


if __name__ == '__main__':
    main()
