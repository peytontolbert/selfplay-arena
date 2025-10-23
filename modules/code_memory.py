"""Code-specific memory operations for HumanEval and similar tasks."""

from __future__ import annotations
import logging
from typing import Any, Dict, List, Optional
from pathlib import Path
import json

from .hybrid import HybridMemory, MemoryConfig

# Optional utilities; provide robust fallbacks if unavailable
try:
    from ..utils.code_utils import extract_function_signature, normalize_code  # type: ignore
except Exception:  # Fallbacks to avoid hard dependency
    try:
        # Reuse existing helper to extract target function name
        from ..utils.bench_utils import extract_target_function_name  # type: ignore
    except Exception:
        extract_target_function_name = None  # type: ignore

    def extract_function_signature(prompt: str):  # type: ignore
        try:
            if extract_target_function_name is not None:
                name = extract_target_function_name(prompt)  # type: ignore
                if name:
                    return f"def {name}("
        except Exception:
            pass
        return None

    def normalize_code(text: str):  # type: ignore
        # Identity fallback – leave code unchanged
        return text

class CodeMemory:
    """Specialized memory operations for code tasks."""
    
    def __init__(
        self,
        memory_dir: Optional[str] = None,
        config: Optional[MemoryConfig] = None
    ):
        if config is None:
            config = MemoryConfig(
                query_dim=512,
                key_dim=64,
                value_dim=64,
                num_heads=4
            )
        
        self.memory = HybridMemory(config)
        if memory_dir:
            memory_dir = Path(memory_dir)
            if memory_dir.exists():
                self.memory = HybridMemory.load(str(memory_dir), config)
                
        # Cache for function signatures
        self.signature_cache: Dict[str, str] = {}
                
    def store_solution(
        self,
        problem_id: str,
        prompt: str,
        solution: str,
        success: bool = True,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """Store a solution with its problem context."""
        if not solution.strip():
            return
            
        # Extract and cache function signature
        signature = self.get_signature(prompt)
        if signature:
            self.signature_cache[problem_id] = signature
            
        # Store with appropriate tags and quality
        quality = 1.0 if success else 0.3
        tags = ["code", "solution", f"problem:{problem_id}"]
        if metadata:
            tags.extend(metadata.get("tags", []))
            
        # Store in memory systems
        self.memory.add(
            uid=f"{problem_id}:{hash(solution)}",
            text=solution,
            tags=tags,
            quality=quality,
            memory_type="product_key"  # Prefer product key for code
        )
        
        # Also store problem-solution pair
        context = f"Problem:\n{prompt}\n\nSolution:\n{solution}"
        self.memory.add(
            uid=f"{problem_id}:context",
            text=context,
            tags=tags + ["context"],
            quality=quality,
            memory_type="hybrid"  # Store in both for different query types
        )
        
    def get_signature(self, prompt: str) -> Optional[str]:
        """Extract function signature from prompt."""
        try:
            return extract_function_signature(prompt)
        except Exception:
            return None
            
    def find_similar_solutions(
        self,
        prompt: str,
        k: int = 5,
        problem_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Find similar solutions for a given problem."""
        # Try signature-based lookup first
        signature = self.get_signature(prompt)
        if signature:
            sig_results = self.memory.query(
                signature,
                k=k,
                memory_type="product_key",
                quality_weight=0.4
            )
            if sig_results:
                return sig_results
                
        # Fall back to semantic search
        return self.memory.query(
            prompt,
            k=k,
            memory_type="hybrid",
            quality_weight=0.3
        )
        
    def enhance_prompt(
        self,
        prompt: str,
        problem_id: Optional[str] = None,
        max_examples: int = 2
    ) -> str:
        """Enhance prompt with relevant examples."""
        similar = self.find_similar_solutions(prompt, k=max_examples, problem_id=problem_id)
        
        if not similar:
            return prompt
            
        # Add examples as comments
        examples = []
        for item in similar:
            if "text" in item:
                code = normalize_code(item["text"])
                examples.append(f"# Similar example (score: {item['score']:.2f}):\n{code}")
                
        if examples:
            enhanced = f"{prompt}\n\n# Reference examples:\n{'#' * 40}\n"
            enhanced += "\n\n".join(examples)
            enhanced += f"\n{'#' * 40}\n\n"
            return enhanced
            
        return prompt
        
    def save(self, out_dir: str) -> None:
        """Save memory state."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        
        # Save memory systems
        self.memory.save(str(out_dir))
        
        # Save signature cache
        with open(out_dir / "signatures.json", "w") as f:
            json.dump(self.signature_cache, f, indent=2)
            
    @classmethod
    def load(
        cls,
        in_dir: str,
        config: Optional[MemoryConfig] = None
    ) -> "CodeMemory":
        """Load memory state."""
        mem = cls(memory_dir=in_dir, config=config)
        
        # Load signature cache
        try:
            with open(Path(in_dir) / "signatures.json") as f:
                mem.signature_cache = json.load(f)
        except Exception:
            mem.signature_cache = {}
            
        return mem
