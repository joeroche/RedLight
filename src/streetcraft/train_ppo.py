"""Backward-compatible wrapper for scripts importing from ``streetcraft.train_ppo``."""
import argparse

from streetcraft.train_v2 import CachedTimedSAC, TimedSAC, linear_value


def main(argv=None):
    # Accept and strip legacy `--sim v2` invocations before forwarding to train_v2.
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--sim', choices=('v2',))
    _, remaining = parser.parse_known_args(argv)

    from streetcraft.train_v2 import main as train_v2_main

    return train_v2_main(remaining)


__all__ = ['linear_value', 'TimedSAC', 'CachedTimedSAC', 'main']

if __name__ == '__main__':
    main()
