import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt


def setup_shared_logger(log_file_path: str):
    path_obj = Path(log_file_path)

    if not path_obj.parent.exists():
        path_obj.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    if logger.hasHandlers():
        logger.handlers.clear()

    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s [%(filename)s]: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    fh = logging.FileHandler(path_obj, mode="a")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    return logger


def plot_settings():
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["mathtext.fontset"] = "stix"

    plt.rcParams["font.size"] = 10
    plt.rcParams["axes.titlesize"] = 10
    plt.rcParams["axes.labelsize"] = 10
    plt.rcParams["xtick.labelsize"] = 8
    plt.rcParams["ytick.labelsize"] = 8
    plt.rcParams["legend.fontsize"] = 10

    plt.rcParams["xtick.direction"] = "in"
    plt.rcParams["ytick.direction"] = "in"
    plt.rcParams["axes.linewidth"] = 1.0
    plt.rcParams["axes.grid"] = True

    plt.rcParams["legend.fancybox"] = False
    plt.rcParams["legend.framealpha"] = 1
    plt.rcParams["legend.edgecolor"] = "black"
    plt.rcParams["legend.handlelength"] = 2
    plt.rcParams["legend.labelspacing"] = 1.0
    plt.rcParams["legend.handletextpad"] = 1.5
    plt.rcParams["legend.markerscale"] = 1.2

    plt.rcParams["figure.dpi"] = 300
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
