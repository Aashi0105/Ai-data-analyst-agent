/**
 * Reads only the initial chunk (up to 8 KiB) of a CSV File to detect header columns.
 * Strips UTF-8 BOM and parses RFC-4180 quoted headers and commas inside quotes.
 */
export async function extractCsvHeadersFromChunk(
  file: File,
  chunkBytes: number = 8192
): Promise<string[]> {
  const chunkText = await file.slice(0, chunkBytes).text();
  return parseCsvHeaderLine(chunkText);
}

/**
 * Parses the first CSV record from a text chunk, handling UTF-8 BOM, CRLF/LF,
 * double-quoted fields, escaped quotes (""), and commas inside quotes.
 */
export function parseCsvHeaderLine(text: string): string[] {
  if (!text) return [];

  // Strip leading UTF-8 BOM if present
  const cleaned = text.charCodeAt(0) === 0xfeff ? text.slice(1) : text;

  const headers: string[] = [];
  let current = "";
  let inQuotes = false;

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
      break;
    } else {
      current += ch;
    }
  }

  headers.push(current.trim());
  return headers.filter((col) => col.length > 0);
}
