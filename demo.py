"""CLI demo running the scripted MemoryMesh conflict, time-travel, and cascade scenarios."""

from __future__ import annotations

from seed_demo import seed_mesh


def main() -> None:
    mesh, decisions = seed_mesh()
    print("=== MemoryMesh Scripted Demo (5+ Scenarios) ===\n")
    for idx, dec in enumerate(decisions, start=1):
        mem = dec["memory"]
        print(
            f"[{idx}] {dec['scenario']} -> {dec['action']} "
            f"(id={mem['id']}, status={mem['status']}, conf={dec['confidence']:.2f})"
        )
        print(f"    Fact: {mem['subject']}.{mem['attribute']} = {mem['value']} [ctx={mem['context']}, date={mem['valid_from']}]")
        print(f"    Reason: {dec['reason']}")
        if dec["stale_risk_ids"]:
            print(f"    Cascade stale_risk: {dec['stale_risk_ids']}")

    print("\n=== Time-Travel: Server A as of 2026-03-10 ===")
    for mem in mesh.as_of("2026-03-10", subject="Server A"):
        print(f"  - {mem.id}: {mem.subject}.{mem.attribute} = {mem.value} ({mem.context}, {mem.valid_from}..{mem.valid_to})")

    print("\n=== Time-Travel: Server A as of 2026-09-15 ===")
    for mem in mesh.as_of("2026-09-15", subject="Server A"):
        print(f"  - {mem.id}: {mem.subject}.{mem.attribute} = {mem.value} ({mem.context}, {mem.valid_from}..{mem.valid_to})")

    print("\n=== Context-Aware Retrieval: 'Server A python version' in production ===")
    for hit in mesh.retrieve("Server A python version", context="production", limit=3):
        m = hit["memory"]
        print(f"  - score={hit['score']:.3f} | {m['id']} ({m['context']}) = {m['value']} | stale_risk={m['stale_risk']}")

    g = mesh.graph()
    print(f"\nGraph Summary: {g['summary']}")


if __name__ == "__main__":
    main()
