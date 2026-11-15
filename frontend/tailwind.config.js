/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      fontFamily: {
        sans: ['-apple-system', 'BlinkMacSystemFont', '"SF Pro Text"', '"Helvetica Neue"', 'sans-serif'],
        display: ['-apple-system', 'BlinkMacSystemFont', '"SF Pro Display"', '"Helvetica Neue"', 'sans-serif'],
      },
      colors: {
        sk: {
          primary: 'rgb(255, 255, 255)',
          secondary: 'rgb(250, 250, 252)',
          tertiary: 'rgb(245, 245, 247)',
          quaternary: 'rgb(232, 232, 237)',
          ink: 'rgb(29, 29, 31)',
          muted: 'rgb(110, 110, 115)',
          subtle: 'rgb(134, 134, 139)',
          blue: 'rgb(0, 113, 227)',
          link: 'rgb(0, 102, 204)',
          green: 'rgb(3, 161, 14)',
          red: 'rgb(227, 0, 0)',
          orange: 'rgb(245, 99, 0)',
          yellow: 'rgb(255, 224, 69)',
        },
      },
    },
  },
  plugins: [],
}
