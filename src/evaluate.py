import numpy as np
from pathlib import Path
from hybrid_search import ProtocolRAGEngine

# Test Data Matrix
ADVANCED_BENCHMARK = [
    # === RFC 768: UDP ===
    {"query": "What fields make up the 8-byte header format of a UDP datagram?", "expected_file": "rfc768.txt"},
    {"query": "How is the pseudo-header conceptualized when computing a UDP checksum?", "expected_file": "rfc768.txt"},
    {"query": "What is the behavior or requirement of a UDP receiver if a computed checksum does not match?", "expected_file": "rfc768.txt"},
    {"query": "What value must be filled in the UDP checksum field if the transmitter chooses not to compute it?", "expected_file": "rfc768.txt"},
    {"query": "How does UDP handle service multiplexing and matching ports to application processes?", "expected_file": "rfc768.txt"},

    # === RFC 791: IPv4 ===
    {"query": "What is the purpose of the Internet Header Length (IHL) field and how is its value calculated?", "expected_file": "rfc791.txt"},
    {"query": "Explain how the Time to Live (TTL) field prevents infinite datagram loops in an internetwork.", "expected_file": "rfc791.txt"},
    {"query": "What are the rules governing IP datagram fragmentation when the Don't Fragment flag is set?", "expected_file": "rfc791.txt"},
    {"query": "How does an IP gateway process a checksum error found in an incoming IPv4 header?", "expected_file": "rfc791.txt"},
    {"query": "Describe the structural layout and bit boundaries of the Type of Service (TOS) field.", "expected_file": "rfc791.txt"},

    # === RFC 792: ICMPv4 ===
    {"query": "What ICMP message type and code are generated when a gateway drops a datagram due to TTL expiration?", "expected_file": "rfc792.txt"},
    {"query": "Describe the structure of an ICMP Destination Unreachable message and how much of the original datagram it must encapsulate.", "expected_file": "rfc792.txt"},
    {"query": "How does the ICMP Echo Request and Echo Reply mechanism validate network-layer reachability?", "expected_file": "rfc792.txt"},
    {"query": "What triggers an ICMP Source Quench message and how should a source host react to it?", "expected_file": "rfc792.txt"},
    {"query": "Explain the parameters and functionality of the Redirect message type in routing optimization.", "expected_file": "rfc792.txt"},

    # === RFC 8200: IPv6 ===
    {"query": "What are the core differences between the base IPv6 header format and the older IPv4 header structure?", "expected_file": "rfc8200.txt"},
    {"query": "How are extension headers chained in an IPv6 packet using the Next Header field sequence?", "expected_file": "rfc8200.txt"},
    {"query": "What is the processing rule for an IPv6 node when it encounters an unrecognized Routing Extension Header?", "expected_file": "rfc8200.txt"},
    {"query": "Explain how Path MTU Discovery (PMTUD) and fragment header processing function in IPv6.", "expected_file": "rfc8200.txt"},
    {"query": "What is the specific bit length and notation design of a standard IPv6 source and destination address?", "expected_file": "rfc8200.txt"},

    # === RFC 9293: TCP ===
    {"query": "What are the primary states and valid transitions in the standard TCP state transition machine?", "expected_file": "rfc9293.txt"},
    {"query": "Describe the specific sequence of flag combinations exchanged during a simultaneous open connection attempt.", "expected_file": "rfc9293.txt"},
    {"query": "How do the R1 and R2 thresholds govern the handling of excessive retransmissions before a connection drops?", "expected_file": "rfc9293.txt"},
    {"query": "What actions occur inside a TCP node when a valid segment arrives containing a set RST control bit?", "expected_file": "rfc9293.txt"},
    {"query": "How does the TCP window scale option modify the maximum allowable receive window size calculation?", "expected_file": "rfc9293.txt"}
]

def run_evaluation():
    engine = ProtocolRAGEngine()
    engine.dense_retriever.search_kwargs["k"] = 15
    engine.sparse_retriever.k = 15

    hits=0
    reciprocal_ranks = []
    print("\n=== Launching True Production Cross-Encoder Evaluation ===")
    print(f"Evaluating {len(ADVANCED_BENCHMARK)} queries using the exact application pipeline...\n")

    for idx, item in enumerate(ADVANCED_BENCHMARK):
        query = item["query"]
        expected = item["expected_file"].lower()

        all_queries = [query]
        all_retrieved_lists = []
        for q in all_queries:
            all_retrieved_lists.append(engine.hybrid_ensemble.invoke(q))
        
        from hybrid_search import reciprocal_rank_fusion
        unified_chunks = reciprocal_rank_fusion(all_retrieved_lists)
        final_reranked_chunks = engine.reranker(query, unified_chunks, top_n=5)

        hit_detected = False
        rank_position = 0
        for rank_idx, doc in enumerate(final_reranked_chunks):
            source_attr = Path(doc.metadata.get("source", "")).name.lower()
            if expected in source_attr:
                hit_detected = True
                rank_position = rank_idx + 1
                break
        
        if hit_detected:
            hits += 1
            rr = 1.0/ rank_position
            reciprocal_ranks.append(rr)
            print(f"\nQuery {idx+1:02d}: SUCCESS | Reranked Position: {rank_position} | RR: {rr:.2f}")
        else:
            reciprocal_ranks.append(0.0)
            print(f"\nQuery {idx+1:02d}: FAILED  | Expected file '{expected}' missed your top 5 rerank list.")

    final_hit_rate = (hits / len(ADVANCED_BENCHMARK)) * 100
    final_mrr = np.mean(reciprocal_ranks)
    print("\n" + "="*40)
    print("   TRUE CHANNELS PERFORMANCE SUMMARY   ")
    print("="*40)
    print(f"  System Hit Rate @K (Top 5)  : {final_hit_rate:.2f}%")
    print(f"  True Engine Production MRR : {final_mrr:.3f}")
    print("="*40)

if __name__ == "__main__":
    run_evaluation()
