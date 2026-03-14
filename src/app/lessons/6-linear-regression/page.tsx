"use client";

import { useState, useMemo, useCallback } from "react";
import {
  Card,
  CardHeader,
  CardTitle,
  CardDescription,
  CardContent,
} from "@/components/ui/card";
import { Tabs, TabsList, TabsTrigger, TabsContent } from "@/components/ui/tabs";
import { Slider } from "@/components/ui/slider";
import { Badge } from "@/components/ui/badge";
import { Separator } from "@/components/ui/separator";
import { Button } from "@/components/ui/button";
import {
  AreaChart,
  Area,
  LineChart,
  Line,
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  ReferenceLine,
  Legend,
} from "recharts";
import "katex/dist/katex.min.css";
import { InlineMath, BlockMath } from "react-katex";

// ─── Seeded PRNG ────────────────────────────────────────────────────────────

function createRng(seed: number) {
  let s0 = seed | 0 || 1;
  let s1 = (seed * 2654435761) | 0 || 1;
  return function next(): number {
    let x = s0;
    const y = s1;
    s0 = y;
    x ^= x << 23;
    x ^= x >> 17;
    x ^= y;
    x ^= y >> 26;
    s1 = x;
    return ((s0 + s1) >>> 0) / 4294967296;
  };
}

function boxMullerNormal(rng: () => number): number {
  const u1 = rng();
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1 + 1e-10)) * Math.cos(2 * Math.PI * u2);
}

// ─── Data Generation ────────────────────────────────────────────────────────

const TRUE_ALPHA = 2;
const TRUE_BETA = 3;
const TRUE_SIGMA = 1.5;
const N_POINTS = 20;

function generateData(n: number, seed: number = 42) {
  const rng = createRng(seed);
  const data: { x: number; y: number }[] = [];
  for (let i = 0; i < n; i++) {
    const x = -2 + (4 * i) / (n - 1); // spread from -2 to 2
    const noise = boxMullerNormal(rng) * TRUE_SIGMA;
    const y = TRUE_ALPHA + TRUE_BETA * x + noise;
    data.push({ x: Math.round(x * 100) / 100, y: Math.round(y * 100) / 100 });
  }
  return data;
}

const FIXED_DATA = generateData(N_POINTS, 42);

// ─── Analytical Bayesian Posterior (Normal-Normal conjugate) ─────────────────

function computePosterior(
  data: { x: number; y: number }[],
  priorMuAlpha: number,
  priorMuBeta: number,
  priorSigmaAlpha: number,
  priorSigmaBeta: number,
  likeSigma: number
) {
  const n = data.length;
  if (n === 0) {
    return {
      postMuAlpha: priorMuAlpha,
      postMuBeta: priorMuBeta,
      postVarAlpha: priorSigmaAlpha ** 2,
      postVarBeta: priorSigmaBeta ** 2,
      postCovAlphaBeta: 0,
    };
  }

  const sumX = data.reduce((s, d) => s + d.x, 0);
  const sumY = data.reduce((s, d) => s + d.y, 0);
  const sumXX = data.reduce((s, d) => s + d.x * d.x, 0);
  const sumXY = data.reduce((s, d) => s + d.x * d.y, 0);

  const s2 = likeSigma ** 2;

  // Prior precision matrix for [alpha, beta]
  const priorPrecAlpha = 1 / (priorSigmaAlpha ** 2);
  const priorPrecBeta = 1 / (priorSigmaBeta ** 2);

  // Posterior precision matrix
  const P00 = priorPrecAlpha + n / s2;
  const P01 = sumX / s2;
  const P10 = sumX / s2;
  const P11 = priorPrecBeta + sumXX / s2;

  // Invert 2x2 matrix
  const det = P00 * P11 - P01 * P10;
  const postVarAlpha = P11 / det;
  const postVarBeta = P00 / det;
  const postCovAlphaBeta = -P01 / det;

  // Posterior mean
  const rAlpha = priorPrecAlpha * priorMuAlpha + sumY / s2;
  const rBeta = priorPrecBeta * priorMuBeta + sumXY / s2;

  const postMuAlpha = postVarAlpha * rAlpha + postCovAlphaBeta * rBeta;
  const postMuBeta = postCovAlphaBeta * rAlpha + postVarBeta * rBeta;

  return { postMuAlpha, postMuBeta, postVarAlpha, postVarBeta, postCovAlphaBeta };
}

function samplePosteriorLines(
  postMuAlpha: number,
  postMuBeta: number,
  postVarAlpha: number,
  postVarBeta: number,
  postCovAlphaBeta: number,
  nSamples: number,
  seed: number
): { alpha: number; beta: number }[] {
  const rng = createRng(seed);
  const samples: { alpha: number; beta: number }[] = [];

  // Cholesky decomposition of 2x2 covariance matrix
  const L00 = Math.sqrt(postVarAlpha);
  const L10 = postCovAlphaBeta / L00;
  const L11 = Math.sqrt(postVarBeta - L10 * L10);

  for (let i = 0; i < nSamples; i++) {
    const z0 = boxMullerNormal(rng);
    const z1 = boxMullerNormal(rng);
    const alpha = postMuAlpha + L00 * z0;
    const beta = postMuBeta + L10 * z0 + L11 * z1;
    samples.push({ alpha, beta });
  }
  return samples;
}

// ─── Log-likelihood calculation ─────────────────────────────────────────────

function logLikelihood(
  data: { x: number; y: number }[],
  alpha: number,
  beta: number,
  sigma: number
): number {
  const n = data.length;
  let sumSq = 0;
  for (const d of data) {
    const residual = d.y - (alpha + beta * d.x);
    sumSq += residual * residual;
  }
  return -n * Math.log(sigma * Math.sqrt(2 * Math.PI)) - sumSq / (2 * sigma * sigma);
}

// ─── Normal PDF ─────────────────────────────────────────────────────────────

function normalPdf(x: number, mu: number, sigma: number): number {
  const z = (x - mu) / sigma;
  return Math.exp(-0.5 * z * z) / (sigma * Math.sqrt(2 * Math.PI));
}

// ─── Code Syntax Highlighting ───────────────────────────────────────────────

function PythonCode({ code }: { code: string }) {
  const highlighted = useMemo(() => {
    return code
      .replace(
        /\b(import|from|as|with|return|if|else|for|in|def|class|and|or|not|True|False|None)\b/g,
        '<span class="text-purple-400">$1</span>'
      )
      .replace(
        /\b(pm|np|az|plt)\b/g,
        '<span class="text-blue-300">$1</span>'
      )
      .replace(
        /\b(Normal|HalfNormal|Model|sample|summary|plot_posterior|plot_trace|plot_ppc|sample_posterior_predictive|Data|MutableData|set_data)\b/g,
        '<span class="text-yellow-300">$1</span>'
      )
      .replace(
        /(#[^\n]*)/g,
        '<span class="text-gray-500">$1</span>'
      )
      .replace(
        /('(?:[^'\\]|\\.)*')/g,
        '<span class="text-green-400">$1</span>'
      )
      .replace(
        /\b(\d+\.?\d*)\b/g,
        '<span class="text-orange-300">$1</span>'
      );
  }, [code]);

  return (
    <pre className="overflow-x-auto rounded-lg bg-gray-950 p-4 text-sm leading-relaxed">
      <code
        className="font-mono text-gray-200"
        dangerouslySetInnerHTML={{ __html: highlighted }}
      />
    </pre>
  );
}

// ─── Main Component ─────────────────────────────────────────────────────────

export default function BayesianLinearRegressionLesson() {
  // Section 3: Interactive fit
  const [userAlpha, setUserAlpha] = useState(0);
  const [userBeta, setUserBeta] = useState(1);
  const [showPosteriorSamples, setShowPosteriorSamples] = useState(false);

  // Section 4: Posterior predictive
  const [nDataPoints, setNDataPoints] = useState(20);

  // Section 5: Prior sensitivity
  const [priorStrength, setPriorStrength] = useState<"weak" | "strong">("weak");
  const [priorDataSize, setPriorDataSize] = useState(5);

  // ─── Section 3 computations ─────────────────────────────────────────────

  const currentLogLik = useMemo(
    () => logLikelihood(FIXED_DATA, userAlpha, userBeta, TRUE_SIGMA),
    [userAlpha, userBeta]
  );

  const maxLogLik = useMemo(() => {
    // OLS solution
    const n = FIXED_DATA.length;
    const sumX = FIXED_DATA.reduce((s, d) => s + d.x, 0);
    const sumY = FIXED_DATA.reduce((s, d) => s + d.y, 0);
    const sumXX = FIXED_DATA.reduce((s, d) => s + d.x * d.x, 0);
    const sumXY = FIXED_DATA.reduce((s, d) => s + d.x * d.y, 0);
    const betaOLS = (n * sumXY - sumX * sumY) / (n * sumXX - sumX * sumX);
    const alphaOLS = (sumY - betaOLS * sumX) / n;
    return logLikelihood(FIXED_DATA, alphaOLS, betaOLS, TRUE_SIGMA);
  }, []);

  const posteriorSamples = useMemo(() => {
    const { postMuAlpha, postMuBeta, postVarAlpha, postVarBeta, postCovAlphaBeta } =
      computePosterior(FIXED_DATA, 0, 0, 10, 10, TRUE_SIGMA);
    return samplePosteriorLines(
      postMuAlpha, postMuBeta, postVarAlpha, postVarBeta, postCovAlphaBeta, 50, 123
    );
  }, []);

  const fittingChartData = useMemo(() => {
    const xMin = -2.5;
    const xMax = 2.5;
    const steps = 100;
    const lineData: Record<string, any>[] = [];
    for (let i = 0; i <= steps; i++) {
      const x = xMin + (xMax - xMin) * (i / steps);
      const entry: Record<string, any> = {
        x: Math.round(x * 100) / 100,
        userLine: Math.round((userAlpha + userBeta * x) * 100) / 100,
      };
      if (showPosteriorSamples) {
        for (let j = 0; j < posteriorSamples.length; j++) {
          const s = posteriorSamples[j];
          entry[`s${j}`] = Math.round((s.alpha + s.beta * x) * 100) / 100;
        }
      }
      lineData.push(entry);
    }
    return lineData;
  }, [userAlpha, userBeta, showPosteriorSamples, posteriorSamples]);

  // ─── Section 4 computations ─────────────────────────────────────────────

  const posteriorPredictiveData = useMemo(() => {
    const data = generateData(nDataPoints, 42);
    const { postMuAlpha, postMuBeta, postVarAlpha, postVarBeta, postCovAlphaBeta } =
      computePosterior(data, 0, 0, 10, 10, TRUE_SIGMA);

    const xMin = -2.5;
    const xMax = 2.5;
    const steps = 80;
    const result: { x: number; mean: number; upper95: number; lower95: number; upper50: number; lower50: number }[] = [];

    for (let i = 0; i <= steps; i++) {
      const x = xMin + (xMax - xMin) * (i / steps);
      const muY = postMuAlpha + postMuBeta * x;
      // Variance of prediction = var(alpha) + 2*x*cov(alpha,beta) + x^2*var(beta) + sigma^2
      const varY = postVarAlpha + 2 * x * postCovAlphaBeta + x * x * postVarBeta + TRUE_SIGMA ** 2;
      const sdY = Math.sqrt(varY);
      result.push({
        x: Math.round(x * 100) / 100,
        mean: Math.round(muY * 100) / 100,
        upper95: Math.round((muY + 1.96 * sdY) * 100) / 100,
        lower95: Math.round((muY - 1.96 * sdY) * 100) / 100,
        upper50: Math.round((muY + 0.674 * sdY) * 100) / 100,
        lower50: Math.round((muY - 0.674 * sdY) * 100) / 100,
      });
    }
    return { data, result };
  }, [nDataPoints]);

  // ─── Section 5 computations ─────────────────────────────────────────────

  const priorSensitivityData = useMemo(() => {
    const data = generateData(priorDataSize, 77);
    const priorSigma = priorStrength === "weak" ? 10 : 0.5;

    const { postMuAlpha, postMuBeta, postVarAlpha, postVarBeta, postCovAlphaBeta } =
      computePosterior(data, 0, 0, priorSigma, priorSigma, TRUE_SIGMA);

    const samples = samplePosteriorLines(
      postMuAlpha, postMuBeta, postVarAlpha, postVarBeta, postCovAlphaBeta, 40, 999
    );

    // Build prior and posterior density for beta
    const betaRange = Array.from({ length: 100 }, (_, i) => -5 + (i * 15) / 99);
    const densityData = betaRange.map((b) => ({
      beta: Math.round(b * 100) / 100,
      prior: normalPdf(b, 0, priorSigma),
      posterior: normalPdf(b, postMuBeta, Math.sqrt(postVarBeta)),
    }));

    // Sample lines chart data
    const xMin = -2.5;
    const xMax = 2.5;
    const lineData: Record<string, any>[] = [];
    for (let i = 0; i <= 60; i++) {
      const x = xMin + (xMax - xMin) * (i / 60);
      const entry: Record<string, any> = { x: Math.round(x * 100) / 100 };
      for (let j = 0; j < samples.length; j++) {
        entry[`s${j}`] = Math.round((samples[j].alpha + samples[j].beta * x) * 100) / 100;
      }
      lineData.push(entry);
    }

    return { data, densityData, lineData, samples, postMuBeta, postSdBeta: Math.sqrt(postVarBeta) };
  }, [priorStrength, priorDataSize]);

  // ─── Render ─────────────────────────────────────────────────────────────

  return (
    <div className="mx-auto max-w-4xl space-y-8 p-6">
      {/* Header */}
      <div>
        <div className="flex items-center gap-3 mb-2">
          <Badge variant="outline" className="text-xs">
            Lesson 6
          </Badge>
          <Badge variant="secondary" className="text-xs">
            Linear Models
          </Badge>
        </div>
        <h1 className="text-3xl font-bold tracking-tight">
          Bayesian Linear Regression
        </h1>
        <p className="text-muted-foreground mt-2">
          From point estimates to full uncertainty quantification. Learn how Bayesian
          regression extends OLS by putting priors on every parameter and returning
          distributions instead of single numbers.
        </p>
      </div>

      <Separator />

      {/* ─── Section 1: OLS vs Bayesian ──────────────────────────────────── */}
      <Card>
        <CardHeader>
          <CardTitle>OLS vs Bayesian Regression</CardTitle>
          <CardDescription>
            Two philosophies for fitting a line to data
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="rounded-lg border border-border p-4 space-y-2">
              <h3 className="font-semibold text-sm flex items-center gap-2">
                <Badge variant="outline">Frequentist OLS</Badge>
              </h3>
              <ul className="text-sm text-muted-foreground space-y-1.5">
                <li>
                  Returns <strong className="text-foreground">point estimates</strong>{" "}
                  for slope and intercept
                </li>
                <li>Uncertainty via standard errors and confidence intervals</li>
                <li>Assumes fixed, unknown parameters</li>
                <li>No way to incorporate prior knowledge</li>
              </ul>
              <div className="pt-2">
                <BlockMath math="\hat{\beta} = (X^T X)^{-1} X^T y" />
              </div>
            </div>
            <div className="rounded-lg border border-blue-500/30 bg-blue-500/5 p-4 space-y-2">
              <h3 className="font-semibold text-sm flex items-center gap-2">
                <Badge>Bayesian</Badge>
              </h3>
              <ul className="text-sm text-muted-foreground space-y-1.5">
                <li>
                  Returns <strong className="text-foreground">full distributions</strong>{" "}
                  (posteriors) for every parameter
                </li>
                <li>Natural uncertainty quantification via credible intervals</li>
                <li>Parameters are random variables with distributions</li>
                <li>Prior knowledge is formally incorporated</li>
              </ul>
              <div className="pt-2">
                <BlockMath math="p(\beta \mid y) \propto p(y \mid \beta)\, p(\beta)" />
              </div>
            </div>
          </div>
          <div className="rounded-lg bg-muted/50 p-4 text-sm">
            <strong>Key advantage:</strong> Bayesian regression gives you a distribution
            of plausible regression lines, not just one &ldquo;best fit&rdquo; line.
            This means you get built-in uncertainty quantification and natural
            regularization through your choice of priors.
          </div>
        </CardContent>
      </Card>

      {/* ─── Section 2: The Model ────────────────────────────────────────── */}
      <Card>
        <CardHeader>
          <CardTitle>The Model</CardTitle>
          <CardDescription>
            Every parameter gets a prior distribution
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="text-sm text-muted-foreground">
            The linear regression model relates an outcome{" "}
            <InlineMath math="y" /> to a predictor <InlineMath math="x" />:
          </div>
          <div className="rounded-lg bg-muted/50 p-4">
            <BlockMath math="y = \alpha + \beta \cdot x + \varepsilon, \quad \varepsilon \sim \text{Normal}(0, \sigma)" />
          </div>
          <div className="text-sm text-muted-foreground">
            In the Bayesian approach, we assign prior distributions to each unknown parameter:
          </div>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            <div className="rounded-lg border border-border p-3 text-center space-y-1">
              <div className="text-xs text-muted-foreground font-medium">Intercept</div>
              <BlockMath math="\alpha \sim \text{Normal}(0, 10)" />
              <div className="text-xs text-muted-foreground">Weakly informative</div>
            </div>
            <div className="rounded-lg border border-border p-3 text-center space-y-1">
              <div className="text-xs text-muted-foreground font-medium">Slope</div>
              <BlockMath math="\beta \sim \text{Normal}(0, 10)" />
              <div className="text-xs text-muted-foreground">Weakly informative</div>
            </div>
            <div className="rounded-lg border border-border p-3 text-center space-y-1">
              <div className="text-xs text-muted-foreground font-medium">Noise</div>
              <BlockMath math="\sigma \sim \text{HalfNormal}(1)" />
              <div className="text-xs text-muted-foreground">Positive only</div>
            </div>
          </div>
          <div className="text-sm text-muted-foreground">
            The likelihood ties everything together. Given parameters{" "}
            <InlineMath math="\alpha, \beta, \sigma" />, each observation is:
          </div>
          <BlockMath math="y_i \sim \text{Normal}(\alpha + \beta \cdot x_i,\; \sigma)" />
          <div className="text-sm text-muted-foreground">
            Bayes&apos; theorem then gives us the posterior distribution over all
            parameters simultaneously, updating our priors with the evidence from data.
          </div>
        </CardContent>
      </Card>

      {/* ─── Section 3: Interactive Fit ──────────────────────────────────── */}
      <Card>
        <CardHeader>
          <CardTitle>Interactive: Fit a Line</CardTitle>
          <CardDescription>
            Drag sliders to adjust the regression line. Then sample from the posterior
            to see the full distribution of plausible lines.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-6">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <div className="space-y-4">
              <div className="space-y-2">
                <div className="flex items-center justify-between text-sm">
                  <span>
                    Intercept <InlineMath math="\alpha" />
                  </span>
                  <Badge variant="outline">{userAlpha.toFixed(1)}</Badge>
                </div>
                <Slider
                  min={-5}
                  max={8}
                  step={0.1}
                  value={[userAlpha]}
                  onValueChange={(v: any) =>
                    setUserAlpha(Array.isArray(v) ? v[0] : v)
                  }
                />
              </div>
              <div className="space-y-2">
                <div className="flex items-center justify-between text-sm">
                  <span>
                    Slope <InlineMath math="\beta" />
                  </span>
                  <Badge variant="outline">{userBeta.toFixed(1)}</Badge>
                </div>
                <Slider
                  min={-5}
                  max={8}
                  step={0.1}
                  value={[userBeta]}
                  onValueChange={(v: any) =>
                    setUserBeta(Array.isArray(v) ? v[0] : v)
                  }
                />
              </div>
              <Separator />
              <div className="space-y-1 text-sm">
                <div className="flex justify-between">
                  <span className="text-muted-foreground">Log-likelihood:</span>
                  <span className="font-mono">{currentLogLik.toFixed(1)}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-muted-foreground">Max log-lik (OLS):</span>
                  <span className="font-mono">{maxLogLik.toFixed(1)}</span>
                </div>
                <div className="w-full bg-muted rounded-full h-2 mt-2">
                  <div
                    className="bg-blue-500 h-2 rounded-full transition-all"
                    style={{
                      width: `${Math.max(0, Math.min(100, 100 * Math.exp(currentLogLik - maxLogLik)))}%`,
                    }}
                  />
                </div>
                <div className="text-xs text-muted-foreground">
                  Relative likelihood: {(100 * Math.exp(currentLogLik - maxLogLik)).toFixed(1)}%
                </div>
              </div>
              <Button
                onClick={() => setShowPosteriorSamples(!showPosteriorSamples)}
                className="w-full"
                variant={showPosteriorSamples ? "secondary" : "default"}
              >
                {showPosteriorSamples ? "Hide Posterior Samples" : "Sample Posterior (50 lines)"}
              </Button>
            </div>
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={fittingChartData} margin={{ top: 5, right: 20, bottom: 5, left: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                  <XAxis
                    dataKey="x"
                    type="number"
                    domain={[-2.5, 2.5]}
                    tickCount={6}
                    tick={{ fontSize: 11 }}
                  />
                  <YAxis domain={[-10, 14]} tickCount={7} tick={{ fontSize: 11 }} />
                  <Tooltip
                    formatter={(value: any) => [Number(value).toFixed(2), ""]}
                    labelFormatter={(label: any) => `x = ${label}`}
                  />
                  {showPosteriorSamples &&
                    posteriorSamples.map((_, j) => (
                      <Line
                        key={`s${j}`}
                        dataKey={`s${j}`}
                        stroke="#60a5fa"
                        strokeWidth={0.7}
                        strokeOpacity={0.3}
                        dot={false}
                        isAnimationActive={false}
                      />
                    ))}
                  <Line
                    dataKey="userLine"
                    stroke="#f97316"
                    strokeWidth={2.5}
                    dot={false}
                    name="Your line"
                    isAnimationActive={false}
                  />
                  {/* Overlay data points using ReferenceLine dots */}
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
          {/* Scatter data overlay (separate small chart) */}
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 5, right: 20, bottom: 20, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                <XAxis
                  dataKey="x"
                  type="number"
                  domain={[-2.5, 2.5]}
                  tickCount={6}
                  tick={{ fontSize: 11 }}
                  name="x"
                />
                <YAxis
                  dataKey="y"
                  type="number"
                  domain={[-10, 14]}
                  tickCount={7}
                  tick={{ fontSize: 11 }}
                  name="y"
                />
                <Tooltip
                  formatter={(value: any) => Number(value).toFixed(2)}
                  labelFormatter={(label: any) => `x = ${label}`}
                />
                <Scatter
                  data={FIXED_DATA}
                  fill="#a78bfa"
                  name="Data"
                  isAnimationActive={false}
                />
                <ReferenceLine
                  y={0}
                  stroke="transparent"
                  label=""
                />
                <Legend />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
          <div className="text-sm text-muted-foreground">
            <strong>Try it:</strong> Adjust the sliders to maximize the log-likelihood.
            Then click &ldquo;Sample Posterior&rdquo; to see 50 lines drawn from the
            Bayesian posterior. Notice how the posterior lines cluster around the
            data &mdash; each one is a plausible fit given the data and prior.
            The spread of lines reflects our uncertainty about the true parameters.
          </div>
        </CardContent>
      </Card>

      {/* ─── Section 4: Posterior Predictive ─────────────────────────────── */}
      <Card>
        <CardHeader>
          <CardTitle>Posterior Predictive</CardTitle>
          <CardDescription>
            Uncertainty bands show credible intervals for new predictions.
            More data narrows the band.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="text-sm text-muted-foreground">
            The posterior predictive distribution combines parameter uncertainty with
            observation noise. For a new <InlineMath math="x^*" />, the predicted{" "}
            <InlineMath math="y^*" /> has variance from both sources:
          </div>
          <BlockMath math="\text{Var}(y^*) = \text{Var}(\alpha) + 2x^*\text{Cov}(\alpha,\beta) + (x^*)^2\text{Var}(\beta) + \sigma^2" />

          <div className="space-y-2">
            <div className="flex items-center justify-between text-sm">
              <span>Number of data points</span>
              <Badge variant="outline">{nDataPoints}</Badge>
            </div>
            <Slider
              min={3}
              max={100}
              step={1}
              value={[nDataPoints]}
              onValueChange={(v: any) =>
                setNDataPoints(Array.isArray(v) ? v[0] : v)
              }
            />
          </div>

          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart
                data={posteriorPredictiveData.result}
                margin={{ top: 5, right: 20, bottom: 5, left: 0 }}
              >
                <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                <XAxis
                  dataKey="x"
                  type="number"
                  domain={[-2.5, 2.5]}
                  tickCount={6}
                  tick={{ fontSize: 11 }}
                />
                <YAxis domain={[-10, 14]} tickCount={7} tick={{ fontSize: 11 }} />
                <Tooltip
                  formatter={(value: any) => Number(value).toFixed(2)}
                  labelFormatter={(label: any) => `x = ${label}`}
                />
                <Area
                  dataKey="upper95"
                  stroke="none"
                  fill="#3b82f6"
                  fillOpacity={0.1}
                  name="95% CI upper"
                  isAnimationActive={false}
                />
                <Area
                  dataKey="lower95"
                  stroke="none"
                  fill="#ffffff"
                  fillOpacity={1}
                  name="95% CI lower"
                  isAnimationActive={false}
                />
                <Area
                  dataKey="upper50"
                  stroke="none"
                  fill="#3b82f6"
                  fillOpacity={0.15}
                  name="50% CI upper"
                  isAnimationActive={false}
                />
                <Area
                  dataKey="lower50"
                  stroke="none"
                  fill="#ffffff"
                  fillOpacity={1}
                  name="50% CI lower"
                  isAnimationActive={false}
                />
                <Line
                  dataKey="mean"
                  stroke="#3b82f6"
                  strokeWidth={2}
                  dot={false}
                  name="Posterior mean"
                  isAnimationActive={false}
                  type="monotone"
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>

          {/* Data scatter for reference */}
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 5, right: 20, bottom: 20, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                <XAxis dataKey="x" type="number" domain={[-2.5, 2.5]} tickCount={6} tick={{ fontSize: 11 }} />
                <YAxis dataKey="y" type="number" domain={[-10, 14]} tickCount={7} tick={{ fontSize: 11 }} />
                <Tooltip
                  formatter={(value: any) => Number(value).toFixed(2)}
                  labelFormatter={(label: any) => `x = ${label}`}
                />
                <Scatter
                  data={posteriorPredictiveData.data}
                  fill="#a78bfa"
                  name={`${nDataPoints} data points`}
                  isAnimationActive={false}
                />
                <Legend />
              </ScatterChart>
            </ResponsiveContainer>
          </div>

          <div className="text-sm text-muted-foreground">
            <strong>Observe:</strong> Slide the data points from 3 to 100 and watch
            how the credible interval narrows. With very few points, the model is highly
            uncertain. With many points, the posterior concentrates around the true line.
            This is the Bayesian version of &ldquo;more data = more confidence.&rdquo;
          </div>
        </CardContent>
      </Card>

      {/* ─── Section 5: Prior Sensitivity ────────────────────────────────── */}
      <Card>
        <CardHeader>
          <CardTitle>Prior Sensitivity</CardTitle>
          <CardDescription>
            See how the choice of prior affects the posterior, especially with limited data
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="text-sm text-muted-foreground">
            A <strong className="text-foreground">weak prior</strong>{" "}
            (<InlineMath math="\sigma = 10" />) lets the data speak.
            A <strong className="text-foreground">strong prior</strong>{" "}
            (<InlineMath math="\sigma = 0.5" />) pulls the posterior toward the prior mean (0).
            The effect is most visible when data is scarce.
          </div>

          <div className="flex flex-wrap gap-4 items-end">
            <Tabs
              value={priorStrength}
              onValueChange={(v) => setPriorStrength(v as "weak" | "strong")}
            >
              <TabsList>
                <TabsTrigger value="weak">Weak Prior (sigma=10)</TabsTrigger>
                <TabsTrigger value="strong">Strong Prior (sigma=0.5)</TabsTrigger>
              </TabsList>
            </Tabs>

            <div className="flex-1 min-w-[200px] space-y-1">
              <div className="flex items-center justify-between text-sm">
                <span>Data points</span>
                <Badge variant="outline">{priorDataSize}</Badge>
              </div>
              <Slider
                min={3}
                max={50}
                step={1}
                value={[priorDataSize]}
                onValueChange={(v: any) =>
                  setPriorDataSize(Array.isArray(v) ? v[0] : v)
                }
              />
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {/* Beta density: prior vs posterior */}
            <div>
              <div className="text-sm font-medium mb-2">
                Prior & Posterior for <InlineMath math="\beta" />
              </div>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart
                    data={priorSensitivityData.densityData}
                    margin={{ top: 5, right: 10, bottom: 5, left: 0 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                    <XAxis dataKey="beta" type="number" domain={[-5, 10]} tickCount={6} tick={{ fontSize: 10 }} />
                    <YAxis tick={{ fontSize: 10 }} />
                    <Tooltip
                      formatter={(value: any) => Number(value).toFixed(4)}
                      labelFormatter={(label: any) => `beta = ${label}`}
                    />
                    <Area
                      dataKey="prior"
                      stroke="#94a3b8"
                      fill="#94a3b8"
                      fillOpacity={0.15}
                      strokeWidth={1.5}
                      name="Prior"
                      isAnimationActive={false}
                    />
                    <Area
                      dataKey="posterior"
                      stroke="#3b82f6"
                      fill="#3b82f6"
                      fillOpacity={0.25}
                      strokeWidth={2}
                      name="Posterior"
                      isAnimationActive={false}
                    />
                    <ReferenceLine x={TRUE_BETA} stroke="#22c55e" strokeDasharray="5 5" label={{ value: "True beta", fontSize: 10, fill: "#22c55e" }} />
                    <Legend />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
              <div className="text-xs text-muted-foreground mt-1">
                Posterior mean: <span className="font-mono">{priorSensitivityData.postMuBeta.toFixed(2)}</span>,
                SD: <span className="font-mono">{priorSensitivityData.postSdBeta.toFixed(2)}</span>
              </div>
            </div>

            {/* Posterior sample lines */}
            <div>
              <div className="text-sm font-medium mb-2">Posterior Sample Lines</div>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart
                    data={priorSensitivityData.lineData}
                    margin={{ top: 5, right: 10, bottom: 5, left: 0 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                    <XAxis dataKey="x" type="number" domain={[-2.5, 2.5]} tickCount={6} tick={{ fontSize: 10 }} />
                    <YAxis domain={[-10, 14]} tickCount={7} tick={{ fontSize: 10 }} />
                    <Tooltip
                      formatter={(value: any) => Number(value).toFixed(2)}
                      labelFormatter={(label: any) => `x = ${label}`}
                    />
                    {priorSensitivityData.samples.map((_, j) => (
                      <Line
                        key={`ps${j}`}
                        dataKey={`s${j}`}
                        stroke={priorStrength === "weak" ? "#60a5fa" : "#f97316"}
                        strokeWidth={0.8}
                        strokeOpacity={0.4}
                        dot={false}
                        isAnimationActive={false}
                      />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          <div className="rounded-lg bg-muted/50 p-4 text-sm space-y-2">
            <div>
              <strong>With a strong prior and few data points:</strong> The posterior
              for <InlineMath math="\beta" /> is pulled toward 0 (the prior mean),
              even though the true slope is 3. This is Bayesian regularization &mdash;
              the prior acts like a penalty on extreme values.
            </div>
            <div>
              <strong>With more data:</strong> Even the strong prior is overwhelmed
              by the likelihood, and the posterior converges to the true value. The
              data eventually wins.
            </div>
          </div>
        </CardContent>
      </Card>

      {/* ─── Section 6: PyMC Code ────────────────────────────────────────── */}
      <Card>
        <CardHeader>
          <CardTitle>PyMC Implementation</CardTitle>
          <CardDescription>
            Full Bayesian linear regression in PyMC
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <PythonCode
            code={`import pymc as pm
import numpy as np
import arviz as az

# Generate or load data
x = np.array([...])  # predictor
y = np.array([...])  # outcome

with pm.Model() as linear_model:
    # Priors
    alpha = pm.Normal('alpha', mu=0, sigma=10)
    beta = pm.Normal('beta', mu=0, sigma=10)
    sigma = pm.HalfNormal('sigma', sigma=1)

    # Linear model
    mu = alpha + beta * x

    # Likelihood
    likelihood = pm.Normal('y', mu=mu, sigma=sigma, observed=y)

    # Sample from posterior
    trace = pm.sample(2000)

# Analyze results
az.summary(trace, var_names=['alpha', 'beta', 'sigma'])
az.plot_trace(trace, var_names=['alpha', 'beta', 'sigma'])
az.plot_posterior(trace, var_names=['alpha', 'beta', 'sigma'])`}
          />

          <div className="text-sm text-muted-foreground space-y-2">
            <p>
              <strong>Line by line:</strong>
            </p>
            <ul className="space-y-1 ml-4 list-disc">
              <li>
                <InlineMath math="\alpha" /> and <InlineMath math="\beta" /> get
                weakly informative Normal priors centered at 0
              </li>
              <li>
                <InlineMath math="\sigma" /> uses HalfNormal since standard deviations
                must be positive
              </li>
              <li>
                <code className="text-xs bg-muted px-1 rounded">mu = alpha + beta * x</code>{" "}
                is the deterministic linear predictor
              </li>
              <li>
                The likelihood connects the model to observed data via a Normal distribution
              </li>
              <li>
                <code className="text-xs bg-muted px-1 rounded">pm.sample(2000)</code>{" "}
                runs MCMC (NUTS sampler) to draw 2000 posterior samples
              </li>
            </ul>
          </div>

          <Separator />

          <div className="text-sm font-medium">Posterior Predictive Checks</div>
          <PythonCode
            code={`with linear_model:
    # Sample new y values from the posterior
    ppc = pm.sample_posterior_predictive(trace)

# Plot observed data vs predicted
az.plot_ppc(ppc, observed_rug=True)

# Get prediction intervals for new x values
x_new = np.linspace(-3, 3, 100)
with linear_model:
    pm.set_data({'x': x_new})  # requires pm.MutableData
    ppc_new = pm.sample_posterior_predictive(trace)`}
          />
          <div className="text-sm text-muted-foreground">
            Posterior predictive checks help you validate that the model generates
            data consistent with what was actually observed. If the PPC looks
            different from the real data, the model may be misspecified.
          </div>
        </CardContent>
      </Card>

      {/* ─── Section 7: Key Takeaways ────────────────────────────────────── */}
      <Card>
        <CardHeader>
          <CardTitle>Key Takeaways</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {[
              {
                title: "Distributions, Not Points",
                desc: "Bayesian regression returns full posterior distributions for slope, intercept, and noise, capturing uncertainty naturally.",
              },
              {
                title: "Priors as Regularization",
                desc: "Informative priors shrink estimates toward prior beliefs, acting like L2 regularization (ridge regression).",
              },
              {
                title: "Uncertainty Quantification",
                desc: "Credible intervals from the posterior predictive tell you exactly how uncertain each prediction is.",
              },
              {
                title: "Data Overwhelms Priors",
                desc: "With enough data, the posterior is dominated by the likelihood. Priors matter most when data is scarce.",
              },
              {
                title: "Posterior Predictive Checks",
                desc: "Generate simulated data from the fitted model to verify it captures the patterns in real data.",
              },
              {
                title: "PyMC Makes It Easy",
                desc: "Just define priors, write the likelihood, and call pm.sample(). PyMC handles the MCMC inference.",
              },
            ].map((item, i) => (
              <div
                key={i}
                className="flex items-start gap-3 rounded-lg border border-border p-3"
              >
                <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-blue-500/10 text-blue-500 text-xs font-bold">
                  {i + 1}
                </div>
                <div>
                  <div className="font-semibold text-sm">{item.title}</div>
                  <div className="text-xs text-muted-foreground mt-0.5">
                    {item.desc}
                  </div>
                </div>
              </div>
            ))}
          </div>
        </CardContent>
      </Card>

      {/* Navigation */}
      <div className="flex items-center justify-between text-sm">
        <a
          href="/lessons/5-hierarchical-models"
          className="text-muted-foreground hover:text-foreground transition-colors"
        >
          &larr; Lesson 5: Hierarchical Models
        </a>
        <a
          href="/lessons/7-model-comparison"
          className="text-muted-foreground hover:text-foreground transition-colors"
        >
          Lesson 7: Model Comparison &rarr;
        </a>
      </div>
    </div>
  );
}
