import {
  GoogleGenerativeAIEmbeddings,
  ChatGoogleGenerativeAI,
} from "@langchain/google-genai";
import { readFileSync } from "fs";
import path from "path";
import "dotenv/config";
const rootDir = process.cwd();

function dotProduct(vecA: number[], vecB: number[]): number {
  return vecA.reduce((sum, val, i) => sum + val * (vecB[i] ?? 0), 0);
}

async function main() {
  // 1. 初始化 Embedding 模型與 Chat 模型
  const embeddings = new GoogleGenerativeAIEmbeddings({
    modelName: "gemini-embedding-2", // 保持一致
    apiKey: process.env.GEMINI_API_KEY!,
  });

  const model = new ChatGoogleGenerativeAI({
    model: "gemini-3.1-flash-lite",
    apiKey: process.env.GEMINI_API_KEY!,
    temperature: 0.1, // 🟢 規範化：進一步調低隨機性，防止 AI 脫稿演出或產生幻覺
  });

  // 2. 讀取本地預存的向量資料
  console.log("⏳ 正在載入預存向量資料...");
  const jsonPath = path.join(rootDir, "data", "qdrant_import_ready.json");
  const localPoints = JSON.parse(readFileSync(jsonPath, "utf-8"));

  // 3. 模擬使用者提問
  const query = "如何排除霧氣";
  console.log(`\n👤 使用者提問: "${query}"`);

  const queryVector = await embeddings.embedQuery(query);

  // 4. 🚀 核心改動：向量搜尋 + 關鍵字混合檢索（Hybrid Retrieval）
  console.log("⏳ 正在進行精準混合檢索與噪音過濾...");

  let candidatePoints = localPoints;

  candidatePoints = localPoints.filter(
    (point: any) => !point.payload.content.includes("..........")
  );

  const keywords = await extractKeywords(model, query);
  console.log(`🔑 動態提取的關鍵字: ${keywords.join(", ")}`);

  // 從過濾後的候選區塊中，計算向量相似度分數並排序
  const k = 20; // 🟢 因為範圍已經縮小到精準的 17 筆，k 取 4~5 筆最有肉的內容就很足夠
  const KEYWORD_BOOST = 0.05; // 每命中一個關鍵字的加分
  const contextChunks = candidatePoints
    .map((point: any) => {
      const vectorScore = dotProduct(queryVector, point.vector);
      // 在 content + sectionTitle 中搜尋關鍵字命中數
      const searchText = `${point.payload.sectionTitle ?? ""} ${
        point.payload.content
      }`;
      const keywordHits = keywords.filter((kw) =>
        searchText.includes(kw)
      ).length;
      return {
        content: point.payload.content,
        sectionTitle: point.payload.sectionTitle ?? "",
        vectorScore,
        keywordScore: keywordHits * KEYWORD_BOOST,
        finalScore: vectorScore + keywordHits * KEYWORD_BOOST,
      };
    })
    .sort((a: any, b: any) => b.finalScore - a.finalScore)
    .slice(0, k);

  // 將檢索到的內文組合成一大段上下文
  const contextText = contextChunks.map((res: any) => res.content).join("\n\n");

  // 5. 🚀 結構化 Prompt 範本（全面規範化角色、安全邊界與台灣市場車輛術語）
  const prompt = `
[SYSTEM ROLE & INSTRUCTIONS]
你是一位極其專業、親切且細心的 Mazda CX-30 智慧車主助理。
你的主要任務是根據下方提供的【車主手冊參考內容】，為車主解答關於車輛操作、燈號排除或功能調整的疑問。

[BEHAVIORAL RULES]
1. ⚠️【安全防線】：只能根據【車主手冊參考內容】的內容進行回答。如果參考內容中完全沒有提到相關解答，請客氣地告知車主：「抱歉，目前手冊參考片段中未提及此功能的操作，建議您翻閱實體手冊或洽詢鄰近的 Mazda 原廠保養廠。」切勿自行編造或引用其他車款的經驗！
2. 【格式規範】：回答時請條理分明。若涉及操作步驟，請使用「1., 2., 3.」標號列出；若涉及多個注意事項，請使用「•」符號。
3. 【語氣在地化】：請使用台灣市場習慣的汽車術語（例如：原廠保養廠、倒車顯影、盲點偵測、車側盲點、i-ACTIVSENSE），語氣要專業、溫暖且肯定。
4.  請確保每個回答都包含完整的章節標題，並且在回答中引用該章節的標題，並提供手冊頁數。
[VEHICLE MANUAL CONTEXT]
${contextText}

[USER QUESTION]
${query}

[ASSISTANT ANSWER]
`;

  console.log("⏳ 正在啟動 Gemini 進行理解與分析並生成回答...");

  // 6. 呼叫 Gemini 生成解答
  const response = await model.invoke(prompt);

  console.log("\n🤖 ====== Mazda 智慧車主助理回答 ======");
  console.log(response.content);
  console.log("====================================");
}

main().catch(console.error);

async function extractKeywords(
  model: ChatGoogleGenerativeAI,
  query: string
): Promise<string[]> {
  const resp = await model.invoke(
    `從以下使用者問題中，提取 2-5 個用於搜尋車主手冊的中文關鍵字（含同義詞和縮寫）。
只回傳 JSON 陣列，不要其他文字。
例如：["盲點", "BSM", "盲點偵測", "關閉"]
使用者問題：${query}`
  );
  try {
    return JSON.parse(resp.content as string);
  } catch {
    // fallback：簡單斷詞
    return query.split(/[\s，。？、]+/).filter((w) => w.length >= 2);
  }
}
