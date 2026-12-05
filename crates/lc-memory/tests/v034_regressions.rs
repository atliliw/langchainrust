use lc_memory::semantic::{MemoryItem, MemoryStore, PromotionPolicy, TwoTierMemory};

#[tokio::test]
async fn duplicate_keys_are_counted_once() {
    let memory =
        TwoTierMemory::new(4).with_policy(PromotionPolicy::default().with_min_importance(0.0));
    memory.put("n", MemoryItem::new("x", "old")).await.unwrap();
    memory.consolidate_namespace("n").await.unwrap();
    memory.put("n", MemoryItem::new("x", "new")).await.unwrap();
    assert_eq!(memory.len_namespace("n").await.unwrap(), 1);
    assert_eq!(memory.clear_namespace("n").await.unwrap(), 1);
    assert_eq!(memory.len_namespace("n").await.unwrap(), 0);
}
