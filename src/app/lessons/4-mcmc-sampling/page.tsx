"use client";

import { useState, useMemo, useCallback, useRef } from "react";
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
import "katex/dist/katex.min.css";
import { InlineMath, BlockMath } from "react-katex";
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
} from "recharts";

// ─── Math Utilities ──────────────────────────────────────────────────────────

function lnGamma(z: number): number {
  const g = 7;
  const c = [
    0.99999999999980993, 676.5203681218851, -1259.1392167224028,
    771.32342877765313, -176.61502916214059, 12.507343278686905,
    -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
  ];
  if (z < 0.5) {
    return Math.log(Math.PI / Math.sin(Math.PI * z)) - lnGamma(1 - z);
  }
  z -= 1;
  let x = c[0];
  for (let i = 1; i < g + 2; i++) {
    x += c[i] / (z + i);
  }
  const t = z + g + 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
}

function betaPdf(x: number, a: number, b: number): number {
  if (x <= 0 || x >= 1) return 0;
  const lnB = lnGamma(a) + lnGamma(b) - lnGamma(a + b);
  return Math.exp((a - 1) * Math.log(x) + (b - 1) * Math.log(1 - x) - lnB);
}

function betaLogPdf(x: number, a: number, b: number): number {
  if (x <= 0 || x >= 1) return -Infinity;
  const lnB = lnGamma(a) + lnGamma(b) - lnGamma(a + b);
  return (a - 1) * Math.log(x) + (b - 1) * Math.log(1 - x) - lnB;
}

// Normal PDF for proposal visualization
function normalPdf(x: number, mu: number, sigma: number): number {
  const z = (x - mu) / sigma;
  return Math.exp(-0.5 * z * z) / (sigma * Math.sqrt(2 * Math.PI));
}

// Box-Muller for normal random
function randn(): number {
  const u1 = Math.random();
  const u2 = Math.random();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

// ─── True PDF data for Beta(5,2) ────────────────────────────────────────────

const TARGET_A = 5;
const TARGET_B = 2;

const truePdfData = Array.from({ length: 200 }, (_, i) => {
  const x = (i + 1) / 201;
  return { x: parseFloat(x.toFixed(4)), pdf: betaPdf(x, TARGET_A, TARGET_B) };
});

// ─── Pre-generated trace data for diagnostics section ────────────────────────

function generateGoodTrace(length: number, seed: number): number[] {
  // Simulate a well-mixing chain around the mode of Beta(5,2) ≈ 0.8
  const trace: number[] = [];
  let x = 0.5;
  let s = seed;
  const seededRand = () => {
    s = (s * 1664525 + 1013904223) & 0x7fffffff;
    return s / 0x7fffffff;
  };
  for (let i = 0; i < length; i++) {
    const proposal = x + (seededRand() - 0.5) * 0.3;
    if (proposal > 0 && proposal < 1) {
      const logAlpha = betaLogPdf(proposal, TARGET_A, TARGET_B) - betaLogPdf(x, TARGET_A, TARGET_B);
      if (Math.log(seededRand()) < logAlpha) {
        x = proposal;
      }
    }
    trace.push(x);
  }
  return trace;
}

function generateBadTrace(length: number, seed: number): number[] {
  // Simulate a poorly-mixing chain with tiny proposal width
  const trace: number[] = [];
  let x = 0.2; // start far from mode
  let s = seed;
  const seededRand = () => {
    s = (s * 1664525 + 1013904223) & 0x7fffffff;
    return s / 0x7fffffff;
  };
  for (let i = 0; i < length; i++) {
    const proposal = x + (seededRand() - 0.5) * 0.02;
    if (proposal > 0 && proposal < 1) {
      const logAlpha = betaLogPdf(proposal, TARGET_A, TARGET_B) - betaLogPdf(x, TARGET_A, TARGET_B);
      if (Math.log(seededRand()) < logAlpha) {
        x = proposal;
      }
    }
    trace.push(x);
  }
  return trace;
}

const goodTrace1 = generateGoodTrace(500, 42);
const goodTrace2 = generateGoodTrace(500, 137);
const badTrace1 = generateBadTrace(500, 99);
const badTrace2 = generateBadTrace(500, 7);

// ─── Component ───────────────────────────────────────────────────────────────

interface MetropolisState {
  current: number;
  samples: number[];
  proposals: { x: number; accepted: boolean; alpha: number }[];
  lastProposal: number | null;
  lastAlpha: number | null;
  lastAccepted: boolean | null;
}

export default function Lesson4() {
  // ─── Metropolis Interactive State ──────────────────────────────────────────
  const [proposalWidth, setProposalWidth] = useState(0.15);
  const [mcmcState, setMcmcState] = useState<MetropolisState>({
    current: 0.5,
    samples: [0.5],
    proposals: [],
    lastProposal: null,
    lastAlpha: null,
    lastAccepted: null,
  });

  const resetMCMC = useCallback(() => {
    setMcmcState({
      current: 0.5,
      samples: [0.5],
      proposals: [],
      lastProposal: null,
      lastAlpha: null,
      lastAccepted: null,
    });
  }, []);

  const stepMCMC = useCallback(() => {
    setMcmcState((prev) => {
      const proposal = prev.current + randn() * proposalWidth;
      // Clamp check
      if (proposal <= 0 || proposal >= 1) {
        // Reject out of bounds
        return {
          ...prev,
          samples: [...prev.samples, prev.current],
          proposals: [...prev.proposals, { x: proposal, accepted: false, alpha: 0 }],
          lastProposal: proposal,
          lastAlpha: 0,
          lastAccepted: false,
        };
      }
      const logPCurrent = betaLogPdf(prev.current, TARGET_A, TARGET_B);
      const logPProposal = betaLogPdf(proposal, TARGET_A, TARGET_B);
      const logAlpha = logPProposal - logPCurrent;
      const alpha = Math.min(1, Math.exp(logAlpha));
      const accepted = Math.random() < alpha;
      const next = accepted ? proposal : prev.current;
      return {
        current: next,
        samples: [...prev.samples, next],
        proposals: [...prev.proposals, { x: proposal, accepted, alpha }],
        lastProposal: proposal,
        lastAlpha: alpha,
        lastAccepted: accepted,
      };
    });
  }, [proposalWidth]);

  const runManySteps = useCallback((n: number) => {
    setMcmcState((prev) => {
      let current = prev.current;
      const newSamples = [...prev.samples];
      const newProposals = [...prev.proposals];
      for (let i = 0; i < n; i++) {
        const proposal = current + randn() * proposalWidth;
        if (proposal <= 0 || proposal >= 1) {
          newSamples.push(current);
          newProposals.push({ x: proposal, accepted: false, alpha: 0 });
          continue;
        }
        const logAlpha = betaLogPdf(proposal, TARGET_A, TARGET_B) - betaLogPdf(current, TARGET_A, TARGET_B);
        const alpha = Math.min(1, Math.exp(logAlpha));
        const accepted = Math.random() < alpha;
        if (accepted) current = proposal;
        newSamples.push(current);
        newProposals.push({ x: proposal, accepted, alpha });
      }
      const lastP = newProposals[newProposals.length - 1];
      return {
        current,
        samples: newSamples,
        proposals: newProposals,
        lastProposal: lastP.x,
        lastAlpha: lastP.alpha,
        lastAccepted: lastP.accepted,
      };
    });
  }, [proposalWidth]);

  // ─── Histogram of MCMC samples ────────────────────────────────────────────
  const histogramData = useMemo(() => {
    const nBins = 30;
    const bins = Array.from({ length: nBins }, (_, i) => ({
      x: parseFloat(((i + 0.5) / nBins).toFixed(3)),
      count: 0,
      pdf: betaPdf((i + 0.5) / nBins, TARGET_A, TARGET_B),
    }));
    const validSamples = mcmcState.samples.filter((s) => s > 0 && s < 1);
    for (const s of validSamples) {
      const idx = Math.min(Math.floor(s * nBins), nBins - 1);
      bins[idx].count++;
    }
    // Normalize histogram to match PDF scale
    const total = validSamples.length;
    const binWidth = 1 / nBins;
    for (const bin of bins) {
      bin.count = total > 0 ? bin.count / (total * binWidth) : 0;
    }
    return bins;
  }, [mcmcState.samples]);

  // ─── Trace plot data ──────────────────────────────────────────────────────
  const traceData = useMemo(() => {
    return mcmcState.samples.map((v, i) => ({ step: i, value: v }));
  }, [mcmcState.samples]);

  // ─── Proposal visualization ────────────────────────────────────────────────
  const proposalVizData = useMemo(() => {
    if (mcmcState.lastProposal === null) return [];
    return Array.from({ length: 100 }, (_, i) => {
      const x = i / 99;
      return {
        x: parseFloat(x.toFixed(3)),
        target: betaPdf(x, TARGET_A, TARGET_B),
        proposal: normalPdf(x, mcmcState.current, proposalWidth) * 0.5,
      };
    });
  }, [mcmcState.current, mcmcState.lastProposal, proposalWidth]);

  // ─── Burn-in state ────────────────────────────────────────────────────────
  const [burnIn, setBurnIn] = useState(50);

  const burnInTraceGood = useMemo(() => {
    return goodTrace1.map((v, i) => ({ step: i, value: v }));
  }, []);

  const burnInTraceTrimmed = useMemo(() => {
    return goodTrace1.slice(burnIn).map((v, i) => ({ step: i + burnIn, value: v }));
  }, [burnIn]);

  // ─── Convergence diagnostics data ─────────────────────────────────────────
  const goodTraceData = useMemo(() => {
    return goodTrace1.map((v, i) => ({
      step: i,
      chain1: v,
      chain2: goodTrace2[i],
    }));
  }, []);

  const badTraceData = useMemo(() => {
    return badTrace1.map((v, i) => ({
      step: i,
      chain1: v,
      chain2: badTrace2[i],
    }));
  }, []);

  // ─── Acceptance rate ──────────────────────────────────────────────────────
  const acceptanceRate = useMemo(() => {
    if (mcmcState.proposals.length === 0) return 0;
    const accepted = mcmcState.proposals.filter((p) => p.accepted).length;
    return accepted / mcmcState.proposals.length;
  }, [mcmcState.proposals]);

  return (
    <div className="max-w-4xl mx-auto px-4 py-8 space-y-8">
      {/* Header */}
      <div>
        <Badge variant="secondary" className="mb-2">
          Lesson 4
        </Badge>
        <h1 className="text-3xl font-bold mb-2">MCMC Sampling</h1>
        <p className="text-muted-foreground text-lg">
          When posteriors have no closed-form solution, we use Markov Chain Monte
          Carlo to draw samples and approximate the answer.
        </p>
      </div>

      <Separator />

      {/* ─── Section 1: What is MCMC? ─────────────────────────────────────── */}
      <Card>
        <CardHeader>
          <CardTitle>Why Do We Need Sampling?</CardTitle>
          <CardDescription>
            Most real-world posteriors cannot be computed analytically
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <p>
            In Lesson 3, we saw that Bayes&apos; theorem gives us the posterior:
          </p>
          <BlockMath math="P(\theta \mid D) = \frac{P(D \mid \theta) \, P(\theta)}{P(D)}" />
          <p>
            The denominator{" "}
            <InlineMath math="P(D) = \int P(D \mid \theta) P(\theta) \, d\theta" />{" "}
            requires integrating over all possible parameter values. For most
            realistic models, this integral has <strong>no closed-form solution</strong>.
          </p>
          <p>
            MCMC solves this by constructing a <strong>Markov chain</strong> whose
            stationary distribution is the posterior. By running the chain long
            enough, we collect samples that approximate the posterior distribution
            &mdash; without ever computing the normalizing constant.
          </p>
          <div className="bg-muted/50 rounded-lg p-4 space-y-2">
            <p className="font-semibold">The Key Insight</p>
            <p>
              We only need to evaluate the <em>unnormalized</em> posterior{" "}
              <InlineMath math="P(D \mid \theta) P(\theta)" /> &mdash; the ratio of
              two unnormalized values cancels the unknown normalizing constant. This
              is what makes MCMC practical.
            </p>
          </div>
        </CardContent>
      </Card>

      {/* ─── Section 2: The Metropolis Algorithm ──────────────────────────── */}
      <Card>
        <CardHeader>
          <CardTitle>The Metropolis-Hastings Algorithm</CardTitle>
          <CardDescription>
            Interactive demo &mdash; sample from a Beta(5, 2) distribution step by step
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-6">
          <div className="space-y-3">
            <p>The algorithm is beautifully simple:</p>
            <ol className="list-decimal list-inside space-y-1 ml-2">
              <li>Start at some position <InlineMath math="\theta_0" /></li>
              <li>
                Propose a new position{" "}
                <InlineMath math="\theta^* \sim \mathcal{N}(\theta_t, \sigma^2)" />
              </li>
              <li>
                Compute acceptance ratio{" "}
                <InlineMath math="\alpha = \min\left(1, \frac{P(\theta^*)}{P(\theta_t)}\right)" />
              </li>
              <li>
                Accept with probability <InlineMath math="\alpha" />, otherwise stay
              </li>
            </ol>
          </div>

          <Separator />

          {/* Controls */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="space-y-2">
              <label className="text-sm font-medium">
                Proposal Width (<InlineMath math="\sigma" />):{" "}
                <span className="text-primary">{proposalWidth.toFixed(2)}</span>
              </label>
              <Slider
                min={0.01}
                max={0.5}
                step={0.01}
                value={[proposalWidth]}
                onValueChange={(v: any) =>
                  setProposalWidth(Array.isArray(v) ? v[0] : v)
                }
              />
              <p className="text-xs text-muted-foreground">
                Too small = slow exploration. Too large = many rejections.
              </p>
            </div>
            <div className="space-y-2">
              <div className="flex flex-wrap gap-2">
                <Button onClick={stepMCMC} size="sm">
                  Step
                </Button>
                <Button onClick={() => runManySteps(10)} size="sm" variant="outline">
                  +10 Steps
                </Button>
                <Button onClick={() => runManySteps(100)} size="sm" variant="outline">
                  +100 Steps
                </Button>
                <Button onClick={() => runManySteps(500)} size="sm" variant="outline">
                  +500 Steps
                </Button>
                <Button onClick={resetMCMC} size="sm" variant="destructive">
                  Reset
                </Button>
              </div>
              <div className="flex flex-wrap gap-2 text-sm">
                <Badge variant="outline">
                  Samples: {mcmcState.samples.length}
                </Badge>
                <Badge variant="outline">
                  Accept rate: {(acceptanceRate * 100).toFixed(1)}%
                </Badge>
                {mcmcState.lastAccepted !== null && (
                  <Badge
                    variant={mcmcState.lastAccepted ? "default" : "destructive"}
                  >
                    {mcmcState.lastAccepted ? "Accepted" : "Rejected"}
                  </Badge>
                )}
              </div>
            </div>
          </div>

          {/* Last step details */}
          {mcmcState.lastProposal !== null && (
            <div className="bg-muted/50 rounded-lg p-3 text-sm font-mono space-y-1">
              <p>
                Current: <InlineMath math={`\\theta_t = ${mcmcState.current.toFixed(4)}`} />
              </p>
              <p>
                Proposal: <InlineMath math={`\\theta^* = ${mcmcState.lastProposal.toFixed(4)}`} />
              </p>
              <p>
                Acceptance probability:{" "}
                <InlineMath math={`\\alpha = ${(mcmcState.lastAlpha ?? 0).toFixed(4)}`} />
              </p>
            </div>
          )}

          {/* Target + Proposal distribution */}
          {proposalVizData.length > 0 && (
            <div>
              <p className="text-sm font-medium mb-2">
                Target distribution (blue) vs. Proposal distribution (orange, scaled)
              </p>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={proposalVizData}>
                    <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                    <XAxis
                      dataKey="x"
                      type="number"
                      domain={[0, 1]}
                      fontSize={12}
                    />
                    <YAxis fontSize={12} />
                    <Tooltip
                      formatter={(v: any) => v.toFixed(3)}
                      labelFormatter={(l: any) => `θ = ${parseFloat(l).toFixed(3)}`}
                    />
                    <Area
                      type="monotone"
                      dataKey="target"
                      stroke="#3b82f6"
                      fill="#3b82f6"
                      fillOpacity={0.15}
                      strokeWidth={2}
                      dot={false}
                      isAnimationActive={false}
                      name="Target PDF"
                    />
                    <Area
                      type="monotone"
                      dataKey="proposal"
                      stroke="#f97316"
                      fill="#f97316"
                      fillOpacity={0.1}
                      strokeWidth={2}
                      dot={false}
                      isAnimationActive={false}
                      name="Proposal"
                    />
                    <ReferenceLine
                      x={mcmcState.current}
                      stroke="#10b981"
                      strokeWidth={2}
                      strokeDasharray="4 4"
                      label={{ value: "current", position: "top", fontSize: 11 }}
                    />
                    {mcmcState.lastProposal !== null &&
                      mcmcState.lastProposal > 0 &&
                      mcmcState.lastProposal < 1 && (
                        <ReferenceLine
                          x={mcmcState.lastProposal}
                          stroke={mcmcState.lastAccepted ? "#10b981" : "#ef4444"}
                          strokeWidth={2}
                          label={{
                            value: mcmcState.lastAccepted ? "accepted" : "rejected",
                            position: "top",
                            fontSize: 11,
                          }}
                        />
                      )}
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          {/* Histogram vs true PDF */}
          <div>
            <p className="text-sm font-medium mb-2">
              Sample histogram vs. true Beta(5, 2) density
            </p>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={histogramData}>
                  <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                  <XAxis dataKey="x" type="number" domain={[0, 1]} fontSize={12} />
                  <YAxis fontSize={12} />
                  <Tooltip
                    formatter={(v: any) => v.toFixed(3)}
                    labelFormatter={(l: any) => `θ = ${parseFloat(l).toFixed(3)}`}
                  />
                  <Area
                    type="monotone"
                    dataKey="pdf"
                    stroke="#3b82f6"
                    fill="none"
                    strokeWidth={2}
                    dot={false}
                    isAnimationActive={false}
                    name="True PDF"
                  />
                  <Area
                    type="stepAfter"
                    dataKey="count"
                    stroke="#a855f7"
                    fill="#a855f7"
                    fillOpacity={0.25}
                    strokeWidth={1}
                    dot={false}
                    isAnimationActive={false}
                    name="MCMC Histogram"
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Trace plot */}
          <div>
            <p className="text-sm font-medium mb-2">Trace (sample path)</p>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={traceData}>
                  <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                  <XAxis dataKey="step" fontSize={12} />
                  <YAxis domain={[0, 1]} fontSize={12} />
                  <Tooltip
                    formatter={(v: any) => v.toFixed(4)}
                    labelFormatter={(l: any) => `Step ${l}`}
                  />
                  <Line
                    type="monotone"
                    dataKey="value"
                    stroke="#3b82f6"
                    strokeWidth={1}
                    dot={false}
                    isAnimationActive={false}
                    name="θ"
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* ─── Section 3: Trace Plots, Burn-in, Thinning ────────────────────── */}
      <Card>
        <CardHeader>
          <CardTitle>Trace Plots &amp; Burn-in</CardTitle>
          <CardDescription>
            Understanding how to interpret and clean up MCMC output
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-6">
          <p>
            A <strong>trace plot</strong> shows the sampled values over time. The
            chain needs time to &ldquo;forget&rdquo; its starting position and reach
            the typical set of the posterior. The initial samples before
            convergence are called <strong>burn-in</strong> (or warm-up) and should
            be discarded.
          </p>

          <div className="space-y-2">
            <label className="text-sm font-medium">
              Burn-in cutoff:{" "}
              <span className="text-primary">{burnIn} samples</span>
            </label>
            <Slider
              min={0}
              max={200}
              step={5}
              value={[burnIn]}
              onValueChange={(v: any) => setBurnIn(Array.isArray(v) ? v[0] : v)}
            />
          </div>

          <div>
            <p className="text-sm font-medium mb-2">
              Full trace &mdash; gray region is discarded burn-in
            </p>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={burnInTraceGood}>
                  <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                  <XAxis dataKey="step" fontSize={12} />
                  <YAxis domain={[0, 1]} fontSize={12} />
                  <Tooltip
                    formatter={(v: any) => v.toFixed(4)}
                    labelFormatter={(l: any) => `Step ${l}`}
                  />
                  <ReferenceLine
                    x={burnIn}
                    stroke="#ef4444"
                    strokeWidth={2}
                    strokeDasharray="6 3"
                    label={{
                      value: `burn-in = ${burnIn}`,
                      position: "top",
                      fontSize: 11,
                    }}
                  />
                  <Line
                    type="monotone"
                    dataKey="value"
                    stroke="#3b82f6"
                    strokeWidth={1}
                    dot={false}
                    isAnimationActive={false}
                    name="θ"
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="bg-muted/50 rounded-lg p-4 space-y-2">
            <p className="font-semibold">Thinning</p>
            <p>
              Because consecutive MCMC samples are correlated, we sometimes keep
              only every <InlineMath math="k" />-th sample (&ldquo;thinning&rdquo;).
              Modern samplers like NUTS produce much less correlated samples, so
              thinning is less necessary in practice. PyMC discards the first 1000
              samples as burn-in (tuning) by default.
            </p>
          </div>
        </CardContent>
      </Card>

      {/* ─── Section 4: NUTS Sampler ──────────────────────────────────────── */}
      <Card>
        <CardHeader>
          <CardTitle>The NUTS Sampler</CardTitle>
          <CardDescription>
            Why PyMC defaults to No-U-Turn Sampling
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <p>
            The Metropolis algorithm we just explored has a major limitation: the
            proposal width <InlineMath math="\sigma" /> must be carefully tuned. Too
            small and the chain explores slowly; too large and most proposals are
            rejected.
          </p>

          <Tabs defaultValue="hmc">
            <TabsList>
              <TabsTrigger value="hmc">Hamiltonian Monte Carlo</TabsTrigger>
              <TabsTrigger value="nuts">NUTS</TabsTrigger>
              <TabsTrigger value="compare">Comparison</TabsTrigger>
            </TabsList>

            <TabsContent value="hmc" className="space-y-3 pt-4">
              <p>
                <strong>Hamiltonian Monte Carlo (HMC)</strong> uses gradient
                information to make intelligent proposals. Think of it as a
                physics simulation:
              </p>
              <ul className="list-disc list-inside space-y-1 ml-2">
                <li>
                  The parameter space is a landscape where the negative log-posterior
                  is the &ldquo;height&rdquo;
                </li>
                <li>
                  We give the particle a random momentum (kick) and simulate its
                  trajectory
                </li>
                <li>
                  The particle naturally rolls toward high-probability regions
                </li>
                <li>
                  The final position becomes our proposal &mdash; with high
                  acceptance probability
                </li>
              </ul>
              <BlockMath math="\mathcal{H}(\theta, p) = -\log P(\theta \mid D) + \frac{1}{2} p^T M^{-1} p" />
              <p className="text-sm text-muted-foreground">
                The Hamiltonian combines potential energy (negative log-posterior)
                and kinetic energy (momentum). Hamilton&apos;s equations preserve the
                total energy, giving high acceptance rates.
              </p>
            </TabsContent>

            <TabsContent value="nuts" className="space-y-3 pt-4">
              <p>
                <strong>NUTS (No-U-Turn Sampler)</strong> improves HMC by
                automatically determining how far to simulate:
              </p>
              <ul className="list-disc list-inside space-y-1 ml-2">
                <li>
                  It builds a trajectory forward and backward in time using a binary
                  tree
                </li>
                <li>
                  It stops when the trajectory starts to double back on itself (the
                  &ldquo;U-turn&rdquo; criterion)
                </li>
                <li>No need to tune the number of leapfrog steps</li>
                <li>
                  During warm-up, it also auto-tunes the step size and mass matrix
                </li>
              </ul>
              <div className="bg-muted/50 rounded-lg p-4">
                <p className="font-semibold">Why PyMC uses NUTS by default</p>
                <p className="mt-1">
                  NUTS is essentially &ldquo;plug and play&rdquo; &mdash; it adapts
                  to the geometry of your posterior automatically. You rarely need to
                  tune sampler parameters manually.
                </p>
              </div>
            </TabsContent>

            <TabsContent value="compare" className="space-y-3 pt-4">
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                <div className="bg-muted/50 rounded-lg p-4">
                  <p className="font-semibold mb-2">Metropolis</p>
                  <ul className="text-sm space-y-1">
                    <li>Random walk proposals</li>
                    <li>No gradient info</li>
                    <li>Requires manual tuning</li>
                    <li>Slow in high dimensions</li>
                    <li>
                      Scales as <InlineMath math="O(d^2)" />
                    </li>
                  </ul>
                </div>
                <div className="bg-muted/50 rounded-lg p-4">
                  <p className="font-semibold mb-2">HMC</p>
                  <ul className="text-sm space-y-1">
                    <li>Gradient-guided proposals</li>
                    <li>High acceptance rate</li>
                    <li>Must tune step count</li>
                    <li>Much better in high dims</li>
                    <li>
                      Scales as <InlineMath math="O(d^{5/4})" />
                    </li>
                  </ul>
                </div>
                <div className="bg-muted/50 rounded-lg p-4 border border-primary/30">
                  <p className="font-semibold mb-2">NUTS</p>
                  <ul className="text-sm space-y-1">
                    <li>Gradient-guided + adaptive</li>
                    <li>Auto trajectory length</li>
                    <li>Auto step size tuning</li>
                    <li>Near-optimal scaling</li>
                    <li>PyMC default</li>
                  </ul>
                </div>
              </div>
            </TabsContent>
          </Tabs>
        </CardContent>
      </Card>

      {/* ─── Section 5: Convergence Diagnostics ───────────────────────────── */}
      <Card>
        <CardHeader>
          <CardTitle>Convergence Diagnostics</CardTitle>
          <CardDescription>
            How to tell if your MCMC sampler has actually converged
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-6">
          <p>
            Running an MCMC chain doesn&apos;t guarantee it has converged to the
            true posterior. We use diagnostics to check.
          </p>

          <Tabs defaultValue="good">
            <TabsList>
              <TabsTrigger value="good">Good Chains</TabsTrigger>
              <TabsTrigger value="bad">Bad Chains</TabsTrigger>
            </TabsList>

            <TabsContent value="good" className="space-y-4 pt-4">
              <p className="text-sm">
                Two independent chains exploring the same region &mdash; they mix
                well and overlap. This is what convergence looks like.
              </p>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={goodTraceData}>
                    <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                    <XAxis dataKey="step" fontSize={12} />
                    <YAxis domain={[0, 1]} fontSize={12} />
                    <Tooltip
                      formatter={(v: any) => v.toFixed(4)}
                      labelFormatter={(l: any) => `Step ${l}`}
                    />
                    <Line
                      type="monotone"
                      dataKey="chain1"
                      stroke="#3b82f6"
                      strokeWidth={1}
                      dot={false}
                      isAnimationActive={false}
                      name="Chain 1"
                    />
                    <Line
                      type="monotone"
                      dataKey="chain2"
                      stroke="#10b981"
                      strokeWidth={1}
                      dot={false}
                      isAnimationActive={false}
                      name="Chain 2"
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
              <div className="flex gap-4">
                <Badge variant="outline" className="text-green-500">
                  R-hat ≈ 1.00
                </Badge>
                <Badge variant="outline" className="text-green-500">
                  ESS &gt; 400
                </Badge>
              </div>
            </TabsContent>

            <TabsContent value="bad" className="space-y-4 pt-4">
              <p className="text-sm">
                Two chains stuck in different regions &mdash; they haven&apos;t
                mixed. The chains disagree, indicating non-convergence.
              </p>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={badTraceData}>
                    <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                    <XAxis dataKey="step" fontSize={12} />
                    <YAxis domain={[0, 1]} fontSize={12} />
                    <Tooltip
                      formatter={(v: any) => v.toFixed(4)}
                      labelFormatter={(l: any) => `Step ${l}`}
                    />
                    <Line
                      type="monotone"
                      dataKey="chain1"
                      stroke="#ef4444"
                      strokeWidth={1}
                      dot={false}
                      isAnimationActive={false}
                      name="Chain 1"
                    />
                    <Line
                      type="monotone"
                      dataKey="chain2"
                      stroke="#f97316"
                      strokeWidth={1}
                      dot={false}
                      isAnimationActive={false}
                      name="Chain 2"
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
              <div className="flex gap-4">
                <Badge variant="outline" className="text-red-500">
                  R-hat &gt; 1.1
                </Badge>
                <Badge variant="outline" className="text-red-500">
                  ESS &lt; 100
                </Badge>
              </div>
            </TabsContent>
          </Tabs>

          <Separator />

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="bg-muted/50 rounded-lg p-4 space-y-2">
              <p className="font-semibold">
                <InlineMath math="\hat{R}" /> (R-hat)
              </p>
              <p className="text-sm">
                Compares variance <em>within</em> chains to variance{" "}
                <em>between</em> chains. If chains have converged to the same
                distribution, these should be similar.
              </p>
              <BlockMath math="\hat{R} = \sqrt{\frac{\hat{V}}{W}} \approx 1.0" />
              <p className="text-sm text-muted-foreground">
                Target: <InlineMath math="\hat{R} < 1.01" />. Values above 1.1
                indicate serious problems.
              </p>
            </div>
            <div className="bg-muted/50 rounded-lg p-4 space-y-2">
              <p className="font-semibold">ESS (Effective Sample Size)</p>
              <p className="text-sm">
                Because MCMC samples are correlated, 1000 MCMC samples may contain
                the information equivalent of only 200 independent samples. ESS
                estimates this effective count.
              </p>
              <BlockMath math="\text{ESS} = \frac{N}{1 + 2\sum_{k=1}^{\infty} \rho_k}" />
              <p className="text-sm text-muted-foreground">
                Target: ESS &gt; 400 per chain. Low ESS means you need more
                samples or a better sampler.
              </p>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* ─── Section 6: PyMC Code ─────────────────────────────────────────── */}
      <Card>
        <CardHeader>
          <CardTitle>MCMC in PyMC</CardTitle>
          <CardDescription>
            How <code>pm.sample()</code> works and how to diagnose results with ArviZ
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-6">
          <div className="space-y-4">
            <p>
              PyMC makes MCMC sampling straightforward. Under the hood,{" "}
              <code>pm.sample()</code> runs NUTS with automatic tuning:
            </p>
            <pre className="bg-muted rounded-lg p-4 text-sm overflow-x-auto">
              <code>{`import pymc as pm
import arviz as az

with pm.Model() as model:
    # Define priors
    theta = pm.Beta("theta", alpha=1, beta=1)

    # Define likelihood
    obs = pm.Binomial("obs", n=100, p=theta, observed=73)

    # Sample from the posterior
    # NUTS is the default sampler
    trace = pm.sample(
        draws=2000,       # Number of samples to draw
        tune=1000,        # Burn-in / warm-up samples (discarded)
        chains=4,         # Number of independent chains
        cores=4,          # Parallel cores to use
        random_seed=42,   # For reproducibility
    )`}</code>
            </pre>
          </div>

          <Separator />

          <div className="space-y-4">
            <p className="font-semibold">Analyzing Results with ArviZ</p>
            <pre className="bg-muted rounded-lg p-4 text-sm overflow-x-auto">
              <code>{`# Summary statistics (mean, sd, HDI, R-hat, ESS)
az.summary(trace, var_names=["theta"])

# Trace plot - check for convergence
az.plot_trace(trace, var_names=["theta"])

# Posterior density plot
az.plot_posterior(trace, var_names=["theta"])

# Rank plots (better than trace plots for diagnostics)
az.plot_rank(trace, var_names=["theta"])

# Check all diagnostics at once
az.plot_energy(trace)  # HMC-specific diagnostic`}</code>
            </pre>
          </div>

          <Separator />

          <div className="space-y-4">
            <p className="font-semibold">What to do when things go wrong</p>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div className="bg-muted/50 rounded-lg p-4 space-y-2">
                <p className="font-semibold text-sm">Divergences</p>
                <p className="text-sm">
                  NUTS reports &ldquo;divergent transitions&rdquo; when the
                  Hamiltonian simulation becomes numerically unstable. This
                  indicates the posterior has difficult geometry.
                </p>
                <pre className="text-xs bg-muted rounded p-2 overflow-x-auto">
                  <code>{`# Fix: increase target_accept
trace = pm.sample(
    target_accept=0.95  # default is 0.8
)`}</code>
                </pre>
              </div>
              <div className="bg-muted/50 rounded-lg p-4 space-y-2">
                <p className="font-semibold text-sm">Reparameterization</p>
                <p className="text-sm">
                  Sometimes the model itself needs to be rewritten to help the
                  sampler. A common trick is the non-centered parameterization:
                </p>
                <pre className="text-xs bg-muted rounded p-2 overflow-x-auto">
                  <code>{`# Instead of:
x = pm.Normal("x", mu=mu, sigma=sigma)

# Use:
x_raw = pm.Normal("x_raw", 0, 1)
x = pm.Deterministic("x",
    mu + sigma * x_raw)`}</code>
                </pre>
              </div>
            </div>
          </div>

          <div className="bg-muted/50 rounded-lg p-4 space-y-2">
            <p className="font-semibold">Practical Checklist</p>
            <ul className="text-sm space-y-1 list-disc list-inside ml-2">
              <li>
                Check <InlineMath math="\hat{R} < 1.01" /> for all parameters
              </li>
              <li>Check ESS &gt; 400 (bulk and tail)</li>
              <li>Look at trace plots &mdash; chains should be &ldquo;hairy caterpillars&rdquo;</li>
              <li>Check for divergent transitions (should be zero)</li>
              <li>Verify the posterior makes scientific sense</li>
            </ul>
          </div>
        </CardContent>
      </Card>

      {/* ─── Navigation ───────────────────────────────────────────────────── */}
      <div className="flex justify-between pt-4">
        <a href="/lessons/3-first-pymc-model" className="inline-flex items-center justify-center rounded-md border border-input bg-background px-4 py-2 text-sm font-medium hover:bg-accent hover:text-accent-foreground">
          &larr; Lesson 3: First PyMC Model
        </a>
        <a href="/lessons/5-hierarchical-models" className="inline-flex items-center justify-center rounded-md border border-input bg-background px-4 py-2 text-sm font-medium hover:bg-accent hover:text-accent-foreground">
          Lesson 5: Hierarchical Models &rarr;
        </a>
      </div>
    </div>
  );
}
