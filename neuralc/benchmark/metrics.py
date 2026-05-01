import subprocess
import time
import statistics
import warnings


MIN_RELIABLE_TIME = 0.05  # 50ms — below this, results are noise-dominated


def measure_execution_time(binary_path, runs=2, warmup=0, timeout=5):
    """
    Measure execution time with warmup, outlier removal, and averaging.
    Returns median time in seconds, or None on failure.
    Warns if measured time is below MIN_RELIABLE_TIME.
    """

    # Warmup runs
    for _ in range(warmup):
        try:
            subprocess.run([binary_path], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=timeout)
        except Exception:
            pass

    # Timed runs
    times = []
    for _ in range(runs):
        try:
            start = time.perf_counter()
            result = subprocess.run(
                [binary_path], stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, timeout=timeout
            )
            end = time.perf_counter()
            if result.returncode == 0:
                times.append(end - start)
        except subprocess.TimeoutExpired:
            return None
        except Exception:
            continue

    if not times:
        return None

    # Remove outliers (outside 1.5 * IQR) if enough samples
    if len(times) >= 5:
        times.sort()
        q1 = times[len(times) // 4]
        q3 = times[3 * len(times) // 4]
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        times = [t for t in times if lower <= t <= upper]

    if not times:
        return None

    median = statistics.median(times)

    if median < MIN_RELIABLE_TIME:
        warnings.warn(
            f"Execution time {median:.4f}s is below {MIN_RELIABLE_TIME}s — "
            f"results may be noise-dominated. Scale up the workload.",
            RuntimeWarning, stacklevel=2
        )

    return median


def compute_speedup(baseline_time, optimized_time):
    """Compute speedup ratio. >1 means optimized is faster."""
    if optimized_time is None or optimized_time <= 0:
        return 0.0
    return baseline_time / optimized_time


def paired_ttest(data_a, data_b):
    """Paired t-test between two sets of measurements."""
    from scipy.stats import ttest_rel
    if len(data_a) < 2 or len(data_b) < 2:
        return 0.0, 1.0
    t_stat, p_value = ttest_rel(data_a, data_b)
    return float(t_stat), float(p_value)


def wilcoxon_test(data_a, data_b):
    """Wilcoxon signed-rank test (non-parametric)."""
    from scipy.stats import wilcoxon
    try:
        stat, p_value = wilcoxon(data_a, data_b)
        return float(stat), float(p_value)
    except ValueError:
        return 0.0, 1.0


def confidence_interval(data, confidence=0.95):
    """Compute mean and confidence interval."""
    import numpy as np
    from scipy.stats import t
    n = len(data)
    if n < 2:
        m = np.mean(data) if data else 0.0
        return m, m, m
    mean = np.mean(data)
    se = np.std(data, ddof=1) / np.sqrt(n)
    h = se * t.ppf((1 + confidence) / 2, n - 1)
    return float(mean), float(mean - h), float(mean + h)
