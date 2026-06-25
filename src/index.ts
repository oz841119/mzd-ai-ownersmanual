import { MarkdownTextSplitter } from "@langchain/textsplitters";
import { readFileSync, writeFileSync } from "fs";
import { GoogleGenerativeAIEmbeddings } from "@langchain/google-genai";
import path from "path";
import "dotenv/config";
const rootDir = process.cwd();
const markdownContent = readFileSync(
  path.join(rootDir, "data", "CX_30_2023-5_8ND6TW24E_202404_Edition1.md"),
  "utf-8"
);
const splitter = new MarkdownTextSplitter({
  chunkOverlap: 300,
  chunkSize: 2000,
});
// 拆分 Markdown 文件
const chunks = await splitter.splitText(markdownContent);
console.log(`🎉 成功切分！共生成 ${chunks.length} 個區塊。`);
console.log("⏳ 正在初始化 Gemini Embedding 模型...");
const embeddings = new GoogleGenerativeAIEmbeddings({
  modelName: "gemini-embedding-2",
  apiKey: process.env.GEMINI_API_KEY!,
});
console.log("⏳ 正在呼叫 Gemini API 進行批量向量化...");
const vectors = await embeddings.embedDocuments(chunks);
const headings = getHeadingsMap(markdownContent);
const qdrantPoints = chunks.map((content, index) => {
  const sectionTitle = findSectionTitle(content, markdownContent, headings);
  return {
    id: index + 1, // Qdrant 的 ID 必須是數字 (int) 或 UUID 字串
    vector: vectors[index], // 這裡放 1536 維度的向量
    payload: {
      // 這裡放你的元數據（真正的內文）
      content: content,
      source: "CX_30_Manual",
      sectionTitle: sectionTitle,
    },
  };
});
const outputPath = path.join(rootDir, "data", "qdrant_import_ready.json");
writeFileSync(outputPath, JSON.stringify(qdrantPoints, null, 2), "utf-8");
console.log(
  `\n🟢 【儲存成功】已將 ${qdrantPoints.length} 筆資料轉為 Qdrant 標準格式並寫入: ${outputPath}`
);

// ===== 解析 Markdown heading 結構 =====
function getHeadingsMap(markdown: string) {
  const lines = markdown.split("\n");
  const headings: { line: number; level: number; text: string }[] = [];

  for (let i = 0; i < lines.length; i++) {
    const match = lines[i]?.match(/^(#{1,4})\s+(.+)/);
    if (match) {
      headings.push({
        line: i + 1,
        level: match[1]?.length ?? 0,
        text: match[2]?.trim() ?? "",
      });
    }
  }
  return headings;
}

// 根據 chunk 在原文中的位置，找到它所屬的標題鏈
function findSectionTitle(
  chunkText: string,
  fullText: string,
  headings: { line: number; level: number; text: string }[]
): string {
  const charIndex = fullText.indexOf(chunkText);
  if (charIndex === -1) return "";

  // 算出 chunk 起始在第幾行
  const lineNumber = fullText.substring(0, charIndex).split("\n").length;

  // 從 headings 中找出 chunk 位置之前的最近標題鏈
  const activeHeadings: string[] = [];
  for (const h of headings) {
    if (h.line > lineNumber) break;
    // 遇到同級或更高級的標題時，截斷後面的
    while (activeHeadings.length >= h.level) activeHeadings.pop();
    activeHeadings.push(h.text);
  }
  return activeHeadings.join(" > ");
}
