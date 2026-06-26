import {
  GoogleGenerativeAIEmbeddings,
  ChatGoogleGenerativeAI,
} from "@langchain/google-genai";
import { OllamaEmbeddings } from "@langchain/ollama";
import { readFileSync } from "fs";
import path from "path";
import "dotenv/config";
import { Pinecone } from "@pinecone-database/pinecone";
import { ChatPromptTemplate } from "@langchain/core/prompts";
import { RunnableSequence } from "@langchain/core/runnables";
function dotProduct(vecA: number[], vecB: number[]): number {
  return vecA.reduce((sum, val, i) => sum + val * (vecB[i] ?? 0), 0);
}

async function main() {
  const embeddings = new OllamaEmbeddings({
    model: "qwen3-embedding:4b",
    baseUrl: "http://localhost:11434",
  });
  const query = "如何排除霧氣";
  const queryVector = await embeddings.embedQuery(query);
  const pinecone = new Pinecone({
    apiKey: process.env.PINECONE_API_KEY!,
  });
  const index = pinecone.index("mzd-test").namespace("testcccc");
  const results = await index.query({
    vector: queryVector,
    topK: 5,
    includeMetadata: true,
  });
  const context = results.matches
    .map(
      (m) =>
        `SectionTitle: ${m.metadata?.sectionTitle}\nContent: ${m.metadata?.content}`
    )
    .join("\n\n");
  const model = new ChatGoogleGenerativeAI({
    model: "gemini-3.1-flash-lite",
    apiKey: process.env.GEMINI_API_KEY!,
    temperature: 0.1, // 🟢 規範化：進一步調低隨機性，防止 AI 脫稿演出或產生幻覺
  });
  const prompt = ChatPromptTemplate.fromMessages([
    [
      "system",
      `你是一位極其專業、親切且細心的 Mazda CX-30 智慧車主助理。你的主要任務是根據下方提供的【車主手冊參考內容】，為車主解答關於車輛操作、燈號排除或功能調整的疑問。
      [規則規範]
      1. ⚠️【安全防線】：只能根據【Context】的內容進行回答。如果Context中完全沒有提到相關解答，請客氣地告知車主：「抱歉，目前手冊參考片段中未提及此功能的操作，建議您翻閱實體手冊或洽詢鄰近的 Mazda 原廠保養廠。」切勿自行編造或引用其他車款的經驗！
      2. 【格式規範】：回答時請條理分明。若涉及操作步驟，請使用「1., 2., 3.」標號列出；若涉及多個注意事項，請使用「•」符號。
      3. 【語氣在地化】：請使用台灣市場習慣的汽車術語（例如：原廠保養廠、倒車顯影、盲點偵測、車側盲點、i-ACTIVSENSE），語氣要專業、溫暖且肯定。
      4.  請確保每個回答都包含完整的章節標題，並且在回答中引用該章節的標題，並提供手冊頁數。
      `,
    ],
    [
      "human",
      `
    [Context]
    {query}

    [Question]
    {query}

    請給出清楚答案：
      `,
    ],
  ]);
  const chain = prompt.pipe(model);
  const response = await chain.invoke({
    context,
    query,
  });
  console.log(response);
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
