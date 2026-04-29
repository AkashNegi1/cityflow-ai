/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        'urban-dark': '#0f172a',
        'urban-light': '#f8fafc',
        'urban-accent': '#3b82f6',
        'urban-success': '#10b981',
        'urban-warning': '#f59e0b',
        'urban-danger': '#ef4444',
      },
      animation: {
        'pulse-slow': 'pulse 3s cubic-bezier(0.4, 0, 0.6, 1) infinite',
      }
    },
  },
  plugins: [],
}