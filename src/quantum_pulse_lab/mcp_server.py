"""Isolated virtual session on stdio. No file, credential or hardware tools."""
from mcp.server.fastmcp import FastMCP

from .agent import apply_update, experiment, observe
from .virtual_lab import Decision, VirtualLab, bounded


def build_server():
    server = FastMCP("Quantum Pulse Lab")
    lab = VirtualLab()

    @server.tool()
    def design_pulse(sequence: str = "Rabi", shape: str = "Gaussian", width_us: float = 12.,
                     area_pi: float = 1., gap_us: float = 18., detuning_khz: float = 0.,
                     full_scale_khz: float = 125., profile: str = "Nominal", seed: int = 17,
                     budget: int = 12, tolerance: float = .005) -> dict:
        """Reset a virtual session. Shapes Gaussian, Blackman, Square. Protocols Rabi, Ramsey, Spin echo.
        Profiles Nominal, Noisy, Drift, Saturation. Budget 1–40. Tolerance is full-scale power RMSE."""
        nonlocal lab
        cfg = experiment(sequence, shape, width_us, area_pi, gap_us, detuning_khz, full_scale_khz)
        lab = VirtualLab(cfg, seed=seed, profile=profile, budget=budget, tolerance=tolerance)
        return get_current_sequence()

    @server.tool()
    def get_current_sequence() -> dict:
        """Read the virtual target, timing and shot status in this process."""
        c = lab.config
        return dict(lab.summary(), sequence=c.sequence, shape=c.shape, width_us=c.width_s*1e6,
                    area_pi=c.area_pi, gap_us=c.gap_s*1e6, detuning_khz=c.detuning_hz/1e3,
                    full_scale_khz=c.full_scale_hz/1e3, samples=len(lab.target), sample_rate_hz=c.rate_hz)

    @server.tool()
    def simulate_sequence() -> dict:
        """Return ideal and nominal direct model predictions without consuming a virtual shot."""
        return dict(target_population=float(lab.sim.ideal.population[-1]),
                    nominal_direct_overlap=lab.sim.direct.fidelity(lab.sim.ideal))

    @server.tool()
    def run_virtual_experiment(policy: str = "Adaptive ILC", shots: int = 1) -> dict:
        """Acquire baseline or advance using Adaptive ILC, Fixed ILC or Open loop. Stops at run limits."""
        bounded(shots, 1, 40, "Shots", integer=True)
        for _ in range(shots):
            if lab.stop_reason:
                break
            lab.step(policy)
        return lab.summary()

    @server.tool()
    def get_oscilloscope_trace(shot: int = 0, start: int = 0, count: int = 256) -> dict:
        """Page through virtual scope data. Shot 0 selects latest. At most 512 samples per page."""
        bounded(shot, 0, len(lab.shots), "Shot", integer=True)
        bounded(start, 0, len(lab.target)-1, "Start", integer=True)
        bounded(count, 1, 512, "Count", integer=True)
        if not lab.shots:
            raise ValueError("Run a virtual shot first.")
        row = lab.shots[shot-1]
        window = slice(start, start+count)
        return dict(shot=row.number, start=start, samples=len(lab.target), time_us=lab.time_us[window].tolist(),
                    target_power_fs=lab.target[window].tolist(), scope_power_fs=row.measured[window].tolist(),
                    drive_v=(row.drive[window]*lab.config.full_scale_v).tolist())

    @server.tool()
    def analyze_waveform_error() -> dict:
        """Get latest residual statistics and time-bin means. Positive residual means power is low."""
        return observe(lab)

    @server.tool()
    def optimize_waveform(expected_shot: int, gain: float, advance_us: float, smoothing_us: float) -> dict:
        """Take one virtual shot after bounded feedback. Gain 0–0.95, advance 0–3 µs, smoothing 0–1 µs."""
        return apply_update(lab, expected_shot, Decision(gain, advance_us, smoothing_us), "MCP")

    @server.tool()
    def compare_iterations() -> dict:
        """Compare baseline, latest and best observed full-window errors."""
        return dict(lab.summary(), baseline=lab.shots[0].summary() if lab.shots else None)

    @server.tool()
    def generate_report() -> dict:
        """Return the in-memory experiment history. No file is written."""
        return lab.report()

    return server


def main():
    build_server().run(transport="stdio")


if __name__ == "__main__":
    main()
