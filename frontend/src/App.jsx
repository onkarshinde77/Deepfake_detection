import React, { useState, useEffect } from 'react'
import { Routes, Route } from 'react-router-dom'
import Header from './components/Header'
import Home from './pages/Home'
import About from './pages/About'

export default function App() {
  // Check local storage or system preference for initial theme
  const [isDark, setIsDark] = useState(() => {
    if (typeof window !== 'undefined') {
      return localStorage.getItem('theme') === 'dark' || 
             (!('theme' in localStorage) && window.matchMedia('(prefers-color-scheme: dark)').matches);
    }
    return true; // default to dark
  })

  // Apply dark/light class to <html> and save to localStorage
  useEffect(() => {
    if (isDark) {
      document.documentElement.classList.add('dark')
      localStorage.setItem('theme', 'dark')
    } else {
      document.documentElement.classList.remove('dark')
      localStorage.setItem('theme', 'light')
    }
  }, [isDark])

  return (
    <div className="min-h-screen bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 selection:bg-cyan-500/30 transition-colors duration-300">
      {/* Background grid */}
      <div className="fixed inset-0 bg-grid opacity-30 pointer-events-none transition-opacity duration-300 dark:opacity-30 opacity-50" />
      {/* Ambient glow blobs */}
      <div className="fixed top-0 left-1/4 w-96 h-96 bg-cyan-600/8 dark:bg-cyan-600/10 rounded-full blur-3xl pointer-events-none transition-colors duration-300" />
      <div className="fixed bottom-0 right-1/4 w-96 h-96 bg-indigo-600/8 dark:bg-indigo-600/10 rounded-full blur-3xl pointer-events-none transition-colors duration-300" />

      <Header isDark={isDark} onThemeToggle={() => setIsDark((p) => !p)} />

      <main className="relative max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-10 pb-20">
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/about" element={<About />} />
        </Routes>
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-200 dark:border-slate-800 py-6 text-center transition-colors duration-300">
        <p className="text-xs text-slate-500 dark:text-slate-600 font-mono">
          DeepScan · EfficientNet-B4 + Transformer · For research and educational use only
        </p>
      </footer>
    </div>
  )
}
