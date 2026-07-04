/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      fontFamily: {
        sans: ['Inter', 'system-ui', 'sans-serif'],
        mono: ['JetBrains Mono', 'Fira Code', 'monospace'],
      },
      colors: {
        surface: '#18181b',
        elevated: '#27272a',
        border: '#3f3f46',
        'border-subtle': '#2a2a2e',
      },
    },
  },
  plugins: [],
}
