import Link from "next/link";

const lessons = [
  {
    num: 1,
    slug: "1-bayes-theorem",
    title: "Bayes' Theorem",
    desc: "Die Grundlage: Prior, Likelihood, Posterior. Interaktive Visualisierung mit dem Medical-Test-Beispiel und der Base Rate Fallacy.",
    badge: "Foundation",
    color: "text-blue-400 border-blue-400/30",
  },
  {
    num: 2,
    slug: "2-distributions",
    title: "Wahrscheinlichkeitsverteilungen",
    desc: "Beta, Normal, Binomial — die Bausteine jedes Bayesianischen Modells. Interaktive Parameter-Exploration.",
    badge: "Foundation",
    color: "text-blue-400 border-blue-400/30",
  },
  {
    num: 3,
    slug: "3-first-pymc-model",
    title: "Erstes PyMC Modell",
    desc: "A/B Test von Grund auf: Priors wählen, Likelihood definieren, Posterior samplen. Bayesian vs. Frequentist.",
    badge: "Applied",
    color: "text-emerald-400 border-emerald-400/30",
  },
  {
    num: 4,
    title: "MCMC Sampling",
    desc: "Wie Metropolis-Hastings und NUTS funktionieren. Trace Plots, Convergence Diagnostics, R-hat.",
    badge: "Theory",
    color: "text-amber-400 border-amber-400/30",
    soon: true,
  },
  {
    num: 5,
    title: "Hierarchische Modelle",
    desc: "Partial Pooling, Shrinkage, Multi-Level Models. Das Radon-Beispiel.",
    badge: "Advanced",
    color: "text-purple-400 border-purple-400/30",
    soon: true,
  },
  {
    num: 6,
    title: "Bayesian Regression",
    desc: "Lineare Regression mit Unsicherheit. Posterior Predictive Checks. Vergleich mit OLS.",
    badge: "Applied",
    color: "text-emerald-400 border-emerald-400/30",
    soon: true,
  },
  {
    num: 7,
    title: "Model Comparison",
    desc: "WAIC, LOO-CV, Bayes Factors. Wann ist ein Modell besser als ein anderes?",
    badge: "Advanced",
    color: "text-purple-400 border-purple-400/30",
    soon: true,
  },
  {
    num: 8,
    title: "Generative Modelle",
    desc: "Prior Predictive Checks, Posterior Predictive Checks. Simulieren vor dem Fitten.",
    badge: "Advanced",
    color: "text-purple-400 border-purple-400/30",
    soon: true,
  },
  {
    num: 9,
    title: "GLMs mit PyMC",
    desc: "Logistic Regression, Poisson Regression. Link Functions und ihre Interpretation.",
    badge: "Applied",
    color: "text-emerald-400 border-emerald-400/30",
    soon: true,
  },
  {
    num: 10,
    title: "Real-World Projekt",
    desc: "Ein komplettes Bayesianisches Analyse-Projekt von Anfang bis Ende mit eigenem Dataset.",
    badge: "Project",
    color: "text-rose-400 border-rose-400/30",
    soon: true,
  },
];

export default function Home() {
  return (
    <div className="space-y-12">
      <div className="space-y-4">
        <h1 className="text-4xl font-bold tracking-tight">
          <span className="text-blue-400">PyMC</span> Learn
        </h1>
        <p className="text-lg text-zinc-400 max-w-2xl">
          Lerne Bayesianische Statistik und PyMC durch interaktive Visualisierungen.
          Jede Lektion erklärt die Theorie und lässt dich Parameter in Echtzeit verändern.
        </p>
        <div className="flex gap-3 text-sm">
          <span className="px-2 py-1 rounded border border-zinc-700 text-zinc-400">10 Lektionen</span>
          <span className="px-2 py-1 rounded border border-zinc-700 text-zinc-400">Interaktiv</span>
          <span className="px-2 py-1 rounded border border-zinc-700 text-zinc-400">PyMC 5</span>
          <span className="px-2 py-1 rounded border border-zinc-700 text-zinc-400">Deutsch</span>
        </div>
      </div>

      <div className="grid gap-4">
        {lessons.map((lesson) => (
          <div key={lesson.num} className={`group rounded-lg border ${lesson.soon ? 'border-zinc-800/50 opacity-50' : 'border-zinc-800 hover:border-zinc-600'} transition-colors`}>
            {lesson.soon ? (
              <div className="p-5 flex items-start gap-4">
                <span className="text-2xl font-bold text-zinc-800 w-8 shrink-0">{lesson.num}</span>
                <div className="space-y-1">
                  <div className="flex items-center gap-2">
                    <h3 className="font-semibold text-zinc-600">{lesson.title}</h3>
                    <span className={`text-[10px] px-1.5 py-0.5 rounded border ${lesson.color}`}>{lesson.badge}</span>
                    <span className="text-[10px] px-1.5 py-0.5 rounded border border-zinc-700 text-zinc-600">coming soon</span>
                  </div>
                  <p className="text-sm text-zinc-700">{lesson.desc}</p>
                </div>
              </div>
            ) : (
              <Link href={`/lessons/${lesson.slug}`} className="block p-5">
                <div className="flex items-start gap-4">
                  <span className="text-2xl font-bold text-zinc-600 group-hover:text-zinc-400 w-8 shrink-0 transition-colors">{lesson.num}</span>
                  <div className="space-y-1">
                    <div className="flex items-center gap-2">
                      <h3 className="font-semibold group-hover:text-white transition-colors">{lesson.title}</h3>
                      <span className={`text-[10px] px-1.5 py-0.5 rounded border ${lesson.color}`}>{lesson.badge}</span>
                    </div>
                    <p className="text-sm text-zinc-400">{lesson.desc}</p>
                  </div>
                  <span className="ml-auto text-zinc-700 group-hover:text-zinc-400 transition-colors shrink-0">→</span>
                </div>
              </Link>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}
