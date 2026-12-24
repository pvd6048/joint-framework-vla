import faulthandler
import os
import time


def sim_progress(stage):
    if os.environ.get("JOINT_SIM_TRACE") == "1":
        print(time.strftime("%H:%M:%S"), "SIM", stage, flush=True)
        # Reset at each milestone. Exit only the isolated simulator after a stall.
        faulthandler.dump_traceback_later(240, exit=True)
