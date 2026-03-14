import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";
import Link from "next/link";

const geistSans = Geist({ variable: "--font-geist-sans", subsets: ["latin"] });
const geistMono = Geist_Mono({ variable: "--font-geist-mono", subsets: ["latin"] });

export const metadata: Metadata = {
  title: "PyMC Learn — Interactive Bayesian Statistics",
  description: "Learn Bayesian statistics and PyMC through interactive visualizations",
};

const lessons = [
  { slug: "1-bayes-theorem", title: "Bayes' Theorem", badge: "Foundation" },
  { slug: "2-distributions", title: "Distributions", badge: "Foundation" },
  { slug: "3-first-pymc-model", title: "First PyMC Model", badge: "Applied" },
  { slug: "4-mcmc-sampling", title: "MCMC Sampling", soon: true },
  { slug: "5-hierarchical-models", title: "Hierarchical Models", soon: true },
  { slug: "6-linear-regression", title: "Bayesian Regression", soon: true },
  { slug: "7-model-comparison", title: "Model Comparison", soon: true },
  { slug: "8-generative-models", title: "Generative Models", soon: true },
  { slug: "9-glms", title: "GLMs with PyMC", soon: true },
  { slug: "10-real-world", title: "Real-World Project", soon: true },
];

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" className="dark">
      <body className={`${geistSans.variable} ${geistMono.variable} antialiased bg-zinc-950 text-zinc-100 min-h-screen`}>
        <nav className="border-b border-zinc-800 bg-zinc-950/80 backdrop-blur-sm sticky top-0 z-50">
          <div className="max-w-5xl mx-auto px-4 py-3 flex items-center justify-between">
            <Link href="/" className="font-bold text-lg hover:text-zinc-300 transition-colors">
              <span className="text-blue-400">PyMC</span> Learn
            </Link>
            <div className="flex items-center gap-4 text-sm text-zinc-400">
              <Link href="/" className="hover:text-zinc-200 transition-colors">Lessons</Link>
              <a href="https://github.com/georgi/pymc-learn" target="_blank" rel="noopener noreferrer" className="hover:text-zinc-200 transition-colors">
                GitHub
              </a>
            </div>
          </div>
        </nav>

        <aside className="hidden lg:block fixed left-0 top-[49px] w-64 h-[calc(100vh-49px)] border-r border-zinc-800 overflow-y-auto bg-zinc-950/50 p-4">
          <h3 className="text-xs font-semibold text-zinc-500 uppercase tracking-wider mb-3">Lessons</h3>
          <ul className="space-y-1">
            {lessons.map((lesson, i) => (
              <li key={lesson.slug}>
                {lesson.soon ? (
                  <span className="flex items-center gap-2 px-3 py-2 text-sm text-zinc-600 rounded-md">
                    <span className="text-xs text-zinc-700 w-5">{i + 1}.</span>
                    {lesson.title}
                    <span className="ml-auto text-[10px] text-zinc-700 border border-zinc-800 rounded px-1">soon</span>
                  </span>
                ) : (
                  <Link
                    href={`/lessons/${lesson.slug}`}
                    className="flex items-center gap-2 px-3 py-2 text-sm text-zinc-400 hover:text-zinc-100 hover:bg-zinc-800/50 rounded-md transition-colors"
                  >
                    <span className="text-xs text-zinc-600 w-5">{i + 1}.</span>
                    {lesson.title}
                  </Link>
                )}
              </li>
            ))}
          </ul>
        </aside>

        <main className="lg:ml-64 max-w-4xl mx-auto px-4 py-8">
          {children}
        </main>

        <footer className="lg:ml-64 border-t border-zinc-800 mt-16">
          <div className="max-w-4xl mx-auto px-4 py-6 text-center text-sm text-zinc-600">
            Built with Next.js, shadcn/ui &amp; Recharts
          </div>
        </footer>
      </body>
    </html>
  );
}
