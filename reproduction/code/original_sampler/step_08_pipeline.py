from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd

from .step_01_config import PlotStyle, SamplingConfig
from .step_02_data import CardDeck, CardDeckBuilder, TimeSeriesLoader
from .step_03_sampler import MonteCarloSampler
from .step_04_analysis import DistributionAnalysis, DistributionAnalyzer
from .step_07_export import SampleExporter
from .storage import storage_path

@dataclass(frozen=True, slots=True)
class PipelineResult:
    raw_curves: pd.DataFrame
    deck: CardDeck
    samples: pd.DataFrame
    analysis: DistributionAnalysis | None
    secondary_analysis: DistributionAnalysis | None

class SamplingPipeline:

    def __init__(
        self,
        config: SamplingConfig,
        *,
        base_directory: Path | str,
    ) -> None:
        self.config = config
        self.base_directory = storage_path(base_directory)

    def run(
        self,
        *,
        analyze: bool,
        progress: bool,
        n_bins: int,
        n_workers: int = 1,
    ) -> PipelineResult:
        MonteCarloSampler.validate_workers(n_workers)
        raw_curves = TimeSeriesLoader(self.config, self.base_directory).load()
        deck = CardDeckBuilder(self.config).build(raw_curves)
        samples = MonteCarloSampler(self.config, deck).generate(
            progress=progress, n_workers=n_workers,
        )
        result = PipelineResult(raw_curves, deck, samples, None, None)
        return self.reanalyze(result, n_bins=n_bins) if analyze else result

    def reanalyze(self, result: PipelineResult, *, n_bins: int = 256) -> PipelineResult:

        analysis = DistributionAnalyzer(self.config, result.deck).analyze(
            result.raw_curves, result.samples, n_bins=n_bins,
        )
        secondary_config = replace(
            self.config,
            aggregation_level=self.config.secondary_aggregation_level,
            chart_period=self.config.secondary_chart_period,
        )
        secondary_analysis = DistributionAnalyzer(secondary_config, result.deck).analyze(
            result.raw_curves, result.samples, n_bins=n_bins,
        )
        return replace(result, analysis=analysis, secondary_analysis=secondary_analysis)

    def plot(
        self,
        result: PipelineResult,
        *,
        style: PlotStyle,
        show: bool,
    ):
        if result.analysis is None or result.secondary_analysis is None:
            raise ValueError("The pipeline result has no analyses; run with analyze=True")
        from .step_05_visualization import DistributionPlotter

        primary_figures = DistributionPlotter(
            self.config,
            result.analysis,
            style,
        ).plot_all(show=False)
        secondary_config = replace(
            self.config,
            aggregation_level=self.config.secondary_aggregation_level,
            chart_period=self.config.secondary_chart_period,
        )
        secondary_figures = DistributionPlotter(
            secondary_config,
            result.secondary_analysis,
            style,
        ).plot_all(show=show)
        return primary_figures + secondary_figures

    @staticmethod
    def export(
        result: PipelineResult,
        output_path: Path | str,
        *,
        float32: bool,
        chunk_rows: int = 50_000,
        progress: bool = True,
        engine: str = "auto",
    ) -> Path:
        return SampleExporter.to_csv(
            result.samples, output_path, float32=float32,
            chunk_rows=chunk_rows, progress=progress, engine=engine,
        )
