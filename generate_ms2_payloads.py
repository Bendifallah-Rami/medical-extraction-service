import json
import pathlib
import sys
from app.parsing.orchestrator import extract_document
from app.parsing.ms2_mapper import map_to_ms2_format

def main():
    root = pathlib.Path(__file__).parent.resolve()
    pdfs = [
        ("Document sans titre.pdf", "document_sans_titre_ms2_payload.json"),
        ("arabic_mixed_test.pdf", "arabic_mixed_ms2_payload.json"),
        ("BAC 2026.pdf", "bac2026_ms2_payload.json")
    ]
    
    print("Generating MS2 Payloads for Phase 8...\n")
    
    for pdf_name, out_name in pdfs:
        pdf_path = root / "test_data" / pdf_name
        out_path = root / out_name
        
        if not pdf_path.exists():
            print(f"Skipping {pdf_name}: file not found.")
            continue
            
        print(f"Processing: {pdf_name}")
        
        try:
            # 1. Full Extraction (Native + OCR fallback if needed)
            result = extract_document(
                pdf_path.read_bytes(),
                filename=pdf_name,
                request_id=f"test-req-{pdf_name}"
            )
            
            # 2. Downstream Mapping to MS2 Contract (Includes our new Arabic mappings)
            ms2_payload = map_to_ms2_format(
                extraction_result=result,
                request_id=f"test-req-{pdf_name}",
                source_language="ar",
                target_language="fr"
            )
            
            # 3. Write out to JSON
            out_path.write_text(json.dumps(ms2_payload, ensure_ascii=False, indent=2), encoding="utf-8")
            
            print(f"  -> Extracted {len(result.content)} blocks.")
            print(f"  -> Mapped Keys: {list(ms2_payload['content'].keys())}")
            print(f"  -> Saved payload to: {out_name}\n")
            
        except Exception as e:
            print(f"  -> Error processing {pdf_name}: {e}\n")

if __name__ == "__main__":
    main()
