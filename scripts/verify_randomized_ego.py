"""Run the public witness gate with actual randomized ego physics enabled."""
import verify_v2_witnesses as witnesses
from streetcraft.ego_randomization import RandomizedEgoEnv
witnesses.UrbanStreetEnv=RandomizedEgoEnv
if __name__=='__main__':witnesses.main()
