"""Training-only difficulty progression from measured clean episode outcomes."""
from collections import deque


class DifficultyCurriculum:
    def __init__(self):
        # ASSUMPTION: why: all-band learners repeatedly fell into early property crashes; begin in the PRD calm band before adding harder timing; drop when: matched nominal transfer rejects this easier-start curriculum.
        self.cap=.35
        # ASSUMPTION: why:32episodes match one original demo stratum and permit several measured stages within1M transitions; drop when: observed stage variance favors another window.
        self.outcomes=deque(maxlen=32)

    def observe(self,clean):
        self.outcomes.append(bool(clean))
        previous=self.cap
        # ASSUMPTION: why:80%clean matches the PRD behavioral target;0.15 increments span calm-to-extreme in five advances without a seed/regime policy input; drop when: matched control rejects advancement or stage size.
        if len(self.outcomes)==self.outcomes.maxlen and sum(self.outcomes)/len(self.outcomes)>=.8 and self.cap<1.:
            self.cap=min(1.,self.cap+.15)
            self.outcomes.clear()
        return previous!=self.cap
