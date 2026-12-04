import type { ControlPayload } from "../net/StreamClient.ts";

export interface ScrubberCallbacks {
  onControl: (payload: ControlPayload) => void;
  onToggleTrajectories: (visible: boolean) => void;
  onForecastChange: (forecastSec: number) => void;
}

export class TimelineScrubber {
  private readonly playBtn: HTMLButtonElement;
  private readonly slider: HTMLInputElement;
  private readonly timeLabel: HTMLSpanElement;
  private readonly horizonSlider: HTMLInputElement;
  private readonly horizonLabel: HTMLSpanElement;
  private readonly trailToggle: HTMLInputElement;
  private readonly speedButtons: NodeListOf<HTMLButtonElement>;
  private playing = true;
  private isScrubbing = false;
  private lastScrubAtMs = 0;
  private forecastSec = 0.6;

  constructor(root: HTMLElement, private readonly callbacks: ScrubberCallbacks) {
    root.innerHTML = `<div class="scrubber-bar micro-panel">
      <button id="btn-play" class="ctrl-btn" type="button" aria-label="Pause playback"><span>Ⅱ</span> PAUSE</button>
      <div class="scrubber-track"><div class="time-head"><label for="time-slider" class="ctrl-label">TIMELINE</label><span id="time-readout">0.000s</span></div><input id="time-slider" type="range" min="0" max="1000" value="0" /></div>
      <div class="speed-group" role="group" aria-label="Playback speed"><span class="dock-label">SPEED</span><button class="speed-btn" data-speed="0.25" type="button">0.25x</button><button class="speed-btn" data-speed="0.5" type="button">0.5x</button><button class="speed-btn active" data-speed="1" type="button">1.0x</button></div>
      <div class="horizon-group"><label for="horizon-slider" class="ctrl-label">FORECAST <span id="horizon-readout">+0.60s</span></label><input id="horizon-slider" type="range" min="0" max="1.5" value="0.60" step="0.05" /></div>
      <label class="toggle-wrap"><input id="trail-toggle" type="checkbox" checked /><span>TRAILS</span></label>
      <span class="key-hint"><kbd>SPACE</kbd> PLAY / PAUSE <kbd>T</kbd> TRAILS</span>
    </div>`;
    this.playBtn = root.querySelector("#btn-play") as HTMLButtonElement;
    this.slider = root.querySelector("#time-slider") as HTMLInputElement;
    this.timeLabel = root.querySelector("#time-readout") as HTMLSpanElement;
    this.horizonSlider = root.querySelector("#horizon-slider") as HTMLInputElement;
    this.horizonLabel = root.querySelector("#horizon-readout") as HTMLSpanElement;
    this.trailToggle = root.querySelector("#trail-toggle") as HTMLInputElement;
    this.speedButtons = root.querySelectorAll(".speed-btn");
    this.bindEvents();
  }

  setPlaying(playing: boolean, notifyServer = true): void {
    this.playing = playing;
    this.playBtn.innerHTML = playing ? "<span>Ⅱ</span> PAUSE" : "<span>▶</span> PLAY";
    this.playBtn.setAttribute("aria-label", playing ? "Pause playback" : "Play playback");
    if (notifyServer) {
      this.callbacks.onControl({ cmd: playing ? "play" : "pause" });
    }
  }

  isPaused(): boolean {
    return !this.playing;
  }

  getForecastSec(): number {
    return this.forecastSec;
  }

  private bindEvents(): void {
    this.playBtn.addEventListener("click", () => this.setPlaying(!this.playing));

    const startScrub = () => {
      this.isScrubbing = true;
      this.lastScrubAtMs = performance.now();
    };
    const endScrub = () => {
      if (this.isScrubbing) {
        this.isScrubbing = false;
        this.lastScrubAtMs = performance.now();
      }
    };
    this.slider.addEventListener("pointerdown", startScrub);
    this.slider.addEventListener("mousedown", startScrub);
    this.slider.addEventListener("touchstart", startScrub, { passive: true });
    window.addEventListener("pointerup", endScrub);
    window.addEventListener("pointercancel", endScrub);
    window.addEventListener("mouseup", endScrub);
    window.addEventListener("touchend", endScrub);

    this.slider.addEventListener("input", () => {
      this.lastScrubAtMs = performance.now();
      const t = Number(this.slider.value) / 1000;
      this.timeLabel.textContent = `${t.toFixed(3)}s`;
      this.callbacks.onControl({ cmd: "set_time", t });
    });

    this.speedButtons.forEach((btn) =>
      btn.addEventListener("click", () => {
        this.speedButtons.forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        this.callbacks.onControl({ cmd: "set_speed", speed: Number(btn.dataset.speed ?? "1") });
      })
    );

    this.horizonSlider.addEventListener("input", () => {
      this.forecastSec = Math.min(1.5, Math.max(0.0, Number(this.horizonSlider.value)));
      this.horizonLabel.textContent = `+${this.forecastSec.toFixed(2)}s`;
      this.callbacks.onForecastChange(this.forecastSec);
      this.callbacks.onControl({
        cmd: "set_horizon",
        horizon_sec: this.forecastSec,
        forecast_sec: this.forecastSec
      });
    });

    this.trailToggle.addEventListener("change", () =>
      this.callbacks.onToggleTrajectories(this.trailToggle.checked)
    );

    window.addEventListener("keydown", (event) => {
      if (
        event.target instanceof HTMLInputElement ||
        event.target instanceof HTMLSelectElement ||
        event.repeat
      ) {
        return;
      }
      if (event.code === "Space") {
        event.preventDefault();
        this.setPlaying(!this.playing);
      }
      if (event.key.toLowerCase() === "t") {
        this.trailToggle.checked = !this.trailToggle.checked;
        this.callbacks.onToggleTrajectories(this.trailToggle.checked);
      }
    });
  }

  pauseForOrbit(): void {
    if (this.playing) {
      this.setPlaying(false);
    }
  }

  setTrailsVisible(visible: boolean): void {
    this.trailToggle.checked = visible;
    this.callbacks.onToggleTrajectories(visible);
  }

  syncTimestamp(tNorm: number): void {
    if (this.isScrubbing || performance.now() - this.lastScrubAtMs < 180) {
      return;
    }
    this.slider.value = String(Math.round(Math.min(1, Math.max(0, tNorm)) * 1000));
    this.timeLabel.textContent = `${tNorm.toFixed(3)}s`;
  }
}
