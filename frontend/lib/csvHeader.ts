export const HEADER_CHUNK_BYTES = 64 * 1024; // 64 KiB

export interface CsvHeaderChunkResult {
  headers: string[];
  headerTooLong: boolean;
}

/**
 * Reads only the initial chunk (up to 64 KiB) of a CSV File to detect header columns.
 * Strips UTF-8 BOM and parses RFC-4180 quoted headers and commas inside quotes.
 * Flags when the first header record exceeds the chunk limit without terminating.
 */
export async function extractCsvHeadersFromChunk(
  file: File,
  chunkBytes: number = HEADER_CHUNK_BYTES
): Promise<CsvHeaderChunkResult> {
  const chunkText = await file.slice(0, chunkBytes).text();
  const { headers, terminated } = parseCsvHeaderRecord(chunkText);
  const headerTooLong = file.size > chunkBytes && !terminated;
  return { headers, headerTooLong };
}

/**
 * Parses the first CSV record from a text chunk, handling UTF-8 BOM, CRLF/LF,
 * double-quoted fields, escaped quotes (""), and commas inside quotes.
 */
export function parseCsvHeaderLine(text: string): string[] {
  return parseCsvHeaderRecord(text).headers;
}

function parseCsvHeaderRecord(text: string): { headers: string[]; terminated: boolean } {
  if (!text) return { headers: [], terminated: false };

  // Strip leading UTF-8 BOM if present
  const cleaned = text.charCodeAt(0) === 0xfeff ? text.slice(1) : text;

  const headers: string[] = [];
  let current = "";
  let inQuotes = false;
  let terminated = false;

  for (let i = 0; i < cleaned.length; i += 1) {
    const ch = cleaned[i];

    if (inQuotes) {
      if (ch === '"') {
        if (i + 1 < cleaned.length && cleaned[i + 1] === '"') {
          current += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        current += ch;
      }
      continue;
    }

    if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      headers.push(current.trim());
      current = "";
    } else if (ch === "\r" || ch === "\n") {
      terminated = true;
      break;
    } else {
      current += ch;
    }
  }

  headers.push(current.trim());
  return {
    headers: headers.filter((col) => col.length > 0),
    terminated,
  };
}
