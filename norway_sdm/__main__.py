"""Run a data, training or publication step from the study directory."""

import argparse

from .study import OUTPUT, PERIODS, REFERENCE


def main():
    parser = argparse.ArgumentParser(prog="python -m norway_sdm", description=__doc__)
    commands = parser.add_subparsers(dest="step", required=True)
    commands.add_parser("reproduce", help="Redraw the selected paper results from reference data")
    download = commands.add_parser("chelsa", help="Cache CHELSA observations and optional rasters")
    download.add_argument("--include-2019", action="store_true")
    download.add_argument("--elevation", action="store_true", help="Also download the global DEM")
    commands.add_parser("prepare", help="Build GBIF assemblages, climate patches and labels")
    sites = commands.add_parser("sites", help="Build the fixed-site climate grids")
    sites.add_argument("--include-2019", action="store_true")
    train = commands.add_parser("train", help="Run the reconstructed fine-tuning recipe")
    train.add_argument("--end-year", type=int, choices=[2017, 2018], required=True)
    train.add_argument("--epochs", type=int, required=True)
    train.add_argument("--seed", type=int, default=42)
    commands.add_parser("figure1", help="ResNet-18 activations and 2018 evaluation")
    commands.add_parser("bergen", help="Bergen raster and architecture panels")
    commands.add_parser("examples", help="Extract Bergen, Sandnes and Lindesnes example tensors")
    commands.add_parser("thresholds", help="Plot the reported comparison table")
    commands.add_parser("observations", help="Map recorded GBIF assemblages and selected species")
    commands.add_parser("violins", help="Redraw the matched violins from reference patch means")
    commands.add_parser("archived-maps", help="Reformat the two original co-occurrence PNGs")
    commands.add_parser("clusters", help="UMAP map and matched climate violins").add_argument(
        "--refit",
        action="store_true",
        help="Fit a new grouping instead of using the paper assignment",
    )
    commands.add_parser("figure5", help="Historical trends, occupancy and turnover").add_argument(
        "--plot-only", action="store_true"
    )
    commands.add_parser(
        "figure6", help="Projected changes at matched sites under RCP8.5"
    ).add_argument(
        "--plot-only", action="store_true", help="Redraw the eight maps from the two change tables"
    )
    community = commands.add_parser("community", help="Community indicators and distributions")
    ig = commands.add_parser("ig", help="Integrated Gradients and relative attribution plots")
    ig.add_argument(
        "--reference", action="store_true", help="Redraw the supplied IG tables without inference"
    )
    for command in (download, sites, community, ig):
        command.add_argument(
            "--projections", action="store_true", help="Include both future periods"
        )
    args = parser.parse_args()

    if args.step == "chelsa":
        from .chelsa import download

        return download(
            range(1991, 2020 if args.include_2019 else 2019),
            elevation=args.elevation,
            projections=args.projections,
        )
    if args.step in ("sites", "prepare"):
        from . import prepare

        if args.step == "sites":
            return prepare.prepare_sites(args.projections, args.include_2019)
        return prepare.prepare_training()

    import matplotlib as mpl
    import torch

    torch.set_num_threads(4)
    mpl.use("Agg")
    mpl.rcParams.update({"font.sans-serif": ["Arial", "DejaVu Sans"], "pdf.fonttype": 42})
    OUTPUT.mkdir(exist_ok=True, parents=True)
    if args.step == "reproduce":
        from . import reproduce

        reproduce.run()
    elif args.step == "examples":
        from . import examples

        examples.extract(OUTPUT / "examples.npz")
    elif args.step == "train":
        from .training import train

        train(args.end_year, args.epochs, args.seed)
    elif args.step == "ig":
        from . import interpretation, variables

        if not args.reference:
            interpretation.run(args.projections)
        for period in PERIODS if args.projections else PERIODS[:1]:
            variables.plot_ig(period, REFERENCE if args.reference else OUTPUT / "interpretation")
    elif args.step == "clusters":
        from . import clusters

        clusters.run(args.refit)
    elif args.step == "violins":
        from .variables import reference_violins

        reference_violins()
    elif args.step == "observations":
        from .graphics import plot_observations

        plot_observations()
    elif args.step == "community":
        from . import community_maps

        community_maps.run(args.projections)
    elif args.step == "figure5":
        from . import figure5

        figure5.run(args.plot_only)
    elif args.step == "figure6":
        from . import figure6

        figure6.run(args.plot_only)
    elif args.step == "figure1":
        from . import resnet_figure

        resnet_figure.run()
    elif args.step == "bergen":
        from . import bergen_figures

        bergen_figures.run()
    elif args.step == "archived-maps":
        from .graphics import plot_archived_cooccurrence

        plot_archived_cooccurrence()
    elif args.step == "thresholds":
        from . import threshold_comparison

        threshold_comparison.run()


if __name__ == "__main__":
    main()
