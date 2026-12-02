// Chuyển ecg_docs.md (markdown rút gọn) thành .docx bằng docx-js.
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell,
  HeadingLevel, AlignmentType, WidthType, ShadingType, BorderStyle, LevelFormat,
  PageBreak, Footer, PageNumber,
} = require("docx");

const SRC = process.argv[2];
const OUT = process.argv[3];
const DIR = path.dirname(SRC);
const FONT = "Arial";
const MONO = "Consolas";
const CONTENT_W = 9026; // A4 (11906) - 2 x 1440 lề

// ------------------------------------------------------------------ inline
function inline(text, base = {}) {
  const t = text.replace(/\\\|/g, "|");
  const parts = t.split(/(\*\*[^*]+\*\*|`[^`]+`|\*[^*\s][^*]*\*)/);
  const runs = [];
  for (const p of parts) {
    if (!p) continue;
    if (p.startsWith("**") && p.endsWith("**")) runs.push(new TextRun({ ...base, text: p.slice(2, -2), bold: true }));
    else if (p.startsWith("`") && p.endsWith("`"))
      runs.push(new TextRun({ ...base, text: p.slice(1, -1), font: MONO, size: (base.size || 22) - 2, color: "8B1E1E" }));
    else if (p.startsWith("*") && p.endsWith("*") && p.length > 2) runs.push(new TextRun({ ...base, text: p.slice(1, -1), italics: true }));
    else runs.push(new TextRun({ ...base, text: p }));
  }
  return runs;
}

// ------------------------------------------------------------------ table
function splitRow(line) {
  const s = line.trim().replace(/\\\|/g, "\u0000");
  return s.replace(/^\|/, "").replace(/\|$/, "").split("|").map(c => c.replace(/\u0000/g, "\\|").trim());
}

function makeTable(lines) {
  const rows = lines.filter(l => !/^\|\s*-{3}/.test(l.trim())).map(splitRow);
  const n = rows[0].length;
  const len = Array(n).fill(4);
  rows.forEach(r => r.forEach((c, i) => { len[i] = Math.max(len[i], Math.min(c.length, 70)); }));
  const total = len.reduce((a, b) => a + b, 0);
  let widths = len.map(l => Math.max(900, Math.round(CONTENT_W * l / total)));
  const scale = CONTENT_W / widths.reduce((a, b) => a + b, 0);
  widths = widths.map(w => Math.floor(w * scale));
  widths[n - 1] += CONTENT_W - widths.reduce((a, b) => a + b, 0);
  const border = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
  const borders = { top: border, bottom: border, left: border, right: border };
  return new Table({
    width: { size: CONTENT_W, type: WidthType.DXA },
    columnWidths: widths,
    rows: rows.map((r, ri) => new TableRow({
      tableHeader: ri === 0,
      cantSplit: true,
      children: r.map((c, ci) => new TableCell({
        width: { size: widths[ci], type: WidthType.DXA },
        borders,
        shading: ri === 0 ? { fill: "DCE6F2", type: ShadingType.CLEAR, color: "auto" } : undefined,
        margins: { top: 60, bottom: 60, left: 100, right: 100 },
        children: [new Paragraph({ spacing: { before: 0, after: 0 }, children: inline(c, { size: 19, bold: ri === 0 }) })],
      })),
    })),
  });
}

// ------------------------------------------------------------------ parse
const lines = fs.readFileSync(SRC, "utf8").split(/\r?\n/);
const body = [];
let numInstance = 0;
let lastWasNumbered = false;

for (let i = 0; i < lines.length; i++) {
  const line = lines[i];
  const t = line.trim();
  if (!t) { lastWasNumbered = false; continue; }

  if (t.startsWith("@@TITLE ")) {
    body.push(new Paragraph({ spacing: { before: 2400, after: 240 }, alignment: AlignmentType.CENTER,
      children: [new TextRun({ text: t.slice(8), bold: true, size: 48, font: FONT, color: "1F3864" })] }));
    continue;
  }
  if (t.startsWith("@@SUBTITLE ")) {
    body.push(new Paragraph({ spacing: { after: 480 }, alignment: AlignmentType.CENTER,
      children: [new TextRun({ text: t.slice(11), size: 24, font: FONT, color: "595959" })] }));
    body.push(new Paragraph({ children: [new PageBreak()] }));
    continue;
  }
  if (t === "@@PAGEBREAK") { body.push(new Paragraph({ children: [new PageBreak()] })); continue; }
  if (t.startsWith("@@FORMULA ")) {
    body.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 200 },
      children: [new TextRun({ text: t.slice(10), font: "Cambria Math", size: 22, italics: true })] }));
    continue;
  }
  if (t.startsWith("@@IMG ")) {
    const [file, caption] = t.slice(6).split("|");
    const buf = fs.readFileSync(path.join(DIR, file));
    const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20); // kích thước PNG
    const dispW = 600, dispH = Math.round(dispW * h / w);
    body.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 60 }, keepNext: true,
      children: [new ImageRun({ type: "png", data: buf, transformation: { width: dispW, height: dispH },
        altText: { title: caption, description: caption, name: file } })] }));
    body.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
      children: [new TextRun({ text: caption, italics: true, size: 18, color: "595959" })] }));
    continue;
  }
  if (t.startsWith("```")) {
    const code = [];
    i++;
    while (i < lines.length && !lines[i].trim().startsWith("```")) code.push(lines[i++]);
    code.forEach((c, k) => body.push(new Paragraph({
      shading: { fill: "F2F2F2", type: ShadingType.CLEAR, color: "auto" },
      spacing: { before: k === 0 ? 120 : 0, after: k === code.length - 1 ? 160 : 0 },
      children: [new TextRun({ text: c.replace(/ /g, " ") || " ", font: MONO, size: 17 })],
    })));
    continue;
  }
  if (t.startsWith("# ")) { body.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t.slice(2))] })); continue; }
  if (t.startsWith("## ")) { body.push(new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t.slice(3))] })); continue; }
  if (t.startsWith("|")) {
    const tl = [];
    while (i < lines.length && lines[i].trim().startsWith("|")) tl.push(lines[i++]);
    i--;
    body.push(makeTable(tl));
    body.push(new Paragraph({ spacing: { before: 0, after: 120 }, children: [] }));
    continue;
  }
  if (t.startsWith("- [ ] ")) {
    body.push(new Paragraph({ indent: { left: 360, hanging: 360 }, spacing: { after: 80 },
      children: [new TextRun({ text: "☐  " }), ...inline(t.slice(6))] }));
    continue;
  }
  if (t.startsWith("- ")) {
    body.push(new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 80 }, children: inline(t.slice(2)) }));
    continue;
  }
  const m = t.match(/^(\d+)\.\s+(.*)$/);
  if (m) {
    if (!lastWasNumbered) numInstance++;
    lastWasNumbered = true;
    body.push(new Paragraph({ numbering: { reference: "numbers", level: 0, instance: numInstance }, spacing: { after: 80 }, children: inline(m[2]) }));
    continue;
  }
  lastWasNumbered = false;
  body.push(new Paragraph({ spacing: { after: 140 }, children: inline(t) }));
}

// ------------------------------------------------------------------ document
const doc = new Document({
  creator: "ecg_app",
  title: "Ứng dụng phân tích ECG theo bài báo 17 — Tài liệu thiết kế",
  styles: {
    default: { document: { run: { font: FONT, size: 22 }, paragraph: { spacing: { line: 276 } } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 34, bold: true, color: "1F3864" },
        paragraph: { spacing: { before: 240, after: 200 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 26, bold: true, color: "2E5597" },
        paragraph: { spacing: { before: 280, after: 120 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: {
    config: [
      { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 360, hanging: 360 } } } }] },
      { reference: "numbers", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 360, hanging: 360 } } } }] },
    ],
  },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ text: "Phân tích ECG theo bài báo 17 · Trang ", size: 16, color: "808080" }),
                 new TextRun({ children: [PageNumber.CURRENT], size: 16, color: "808080" })] })] }) },
    children: body,
  }],
});

Packer.toBuffer(doc).then(buf => { fs.writeFileSync(OUT, buf); console.log("wrote", OUT, buf.length, "bytes"); });
