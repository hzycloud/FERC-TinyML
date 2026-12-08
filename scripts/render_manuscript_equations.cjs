"use strict";

const fs = require("fs");
const path = require("path");
const sharp = require("sharp");
const { mathjax } = require("mathjax-full/js/mathjax.js");
const { TeX } = require("mathjax-full/js/input/tex.js");
const { SVG } = require("mathjax-full/js/output/svg.js");
const { liteAdaptor } = require("mathjax-full/js/adaptors/liteAdaptor.js");
const { RegisterHTMLHandler } = require("mathjax-full/js/handlers/html.js");
const { AllPackages } = require("mathjax-full/js/input/tex/AllPackages.js");

const adaptor = liteAdaptor();
RegisterHTMLHandler(adaptor);
const tex = new TeX({ packages: AllPackages });
const out = new SVG({ fontCache: "local" });
const document = mathjax.document("", { InputJax: tex, OutputJax: out });

function svgDataUri(latex) {
  const html = adaptor.outerHTML(document.convert(latex, { display: true }));
  const start = html.indexOf("<svg");
  const end = html.indexOf("</svg>");
  let svg = start !== -1 && end !== -1 ? html.slice(start, end + 6) : html;
  svg = svg.replace(/<\?xml[^>]*>/g, "");
  if (!/xmlns="http:\/\/www\.w3\.org\/2000\/svg"/.test(svg)) {
    svg = svg.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ');
  }
  svg = svg.replace(/currentColor/g, "#000000");
  return "data:image/svg+xml;base64," + Buffer.from(svg).toString("base64");
}

async function render(latex, outputPath) {
  const encoded = svgDataUri(latex).split(",", 2)[1];
  await sharp(Buffer.from(encoded, "base64"), { density: 600 })
    .png()
    .toFile(outputPath);
}

async function main() {
  const output = path.resolve("papers/manuscript_docx/equations");
  fs.mkdirSync(output, { recursive: true });
  const equations = {
    eq1_dirichlet:
      String.raw`\alpha_c=e_c+1,\qquad p_c=\frac{\alpha_c}{\sum_{j=1}^{C}\alpha_j}`,
    eq2_route:
      String.raw`\max_{j>k}\left[I_j-\lambda\frac{C_j-C_k}{C_K-C_1}\right]>I_k`,
    eq3_cic:
      String.raw`U_{m,n}=\mathrm{BetaInv}\left(1-\delta;\,m+1,\,n-m\right)`,
    eq4_selective:
      String.raw`R_{\mathrm{sel}}=\Pr(Y\ne\hat{Y}\mid A=1),\qquad A=\mathbb{I}\{u(X)\le\tau\}`,
  };
  for (const [name, latex] of Object.entries(equations)) {
    await render(latex, path.join(output, `${name}.png`));
  }
  fs.writeFileSync(
    path.join(output, "manifest.json"),
    JSON.stringify({ status: "PASS_EQUATIONS", equations }, null, 2) + "\n",
  );
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
