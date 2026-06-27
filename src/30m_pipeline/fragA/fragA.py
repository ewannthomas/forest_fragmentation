import generate_deforested
import make_clumps
import trash_cleanup
import time

# =============================
# CONFIG
# =============================

BLOCK_SIZE = 8192
NUM_WORKERS = 20
PIXEL_RESOLUTION = 30

# =============================



def main(THRESHOLD):

    # 1. Generate deforested raster
    generate_deforested.main(BLOCK_SIZE, NUM_WORKERS, PIXEL_RESOLUTION, THRESHOLD)

    # 2. Identify clumps 
    make_clumps.main(BLOCK_SIZE, NUM_WORKERS, PIXEL_RESOLUTION, THRESHOLD)

    # 4. Clean up holding directory
    trash_cleanup.main(PIXEL_RESOLUTION, THRESHOLD)

    



if __name__ == "__main__":

    start_time = time.time()


    values = [x/100 for x in range(1, 100, 1)]
    for perc in values:
        THRESHOLD = perc
        main(THRESHOLD)

    end_time = time.time()
    elapsed = end_time - start_time
    minutes = int(elapsed // 60)
    seconds = int(elapsed % 60)

print("**********************************************************************************")
print(f"**Total execution time**: {minutes}m {seconds}s")
print("**********************************************************************************")
