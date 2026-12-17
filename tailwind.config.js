module.exports = {
  content: ["public/index.html"],
  theme: {
    extend: {
      fontFamily: {
        sans: ["Inter", "system-ui", "sans-serif"],
        display: ['"Space Grotesk"', "system-ui", "sans-serif"],
        mono: ["JetBrains Mono", "monospace"],
      },
      colors: {
        surface: "#ffffff",
        subtle: "#fbfaf7",
        muted: "#f0ede4",
        border: "#eae7de",
        text: "#14140f",
        "text-secondary": "#63615a",
        accent: "#1f9d5c",
      },
    },
  },
};
