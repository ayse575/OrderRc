# Multi-Start Swap

Run the modules from the project root with python -m experiments.experiment1, experiments.experiment2 and experiments.experiment3. Use experiments.experiment1 --reference40 and experiments.experiment3 --sizes 20 for the separate runs.

The first start is Greedy. Other permutations come from NumPy default_rng([42, d, seed]). Total starts are 50 below 20 nodes, 100 for 20–39 and 200 from 40, capped at d factorial. Selection minimizes the original objective before thresholding. Ties keep the earliest solution.

For this refresh the existing exact orders were refitted and checked against their recorded loss. Exact timings are historical. Both heuristics were recomputed. Parallel search timings are descriptive. Experiment 3 reuses matching Experiment 1 orders. The two 40-node examples are selected cases, not a random benchmark.
