/* Per-game receipts. At most one completion per stable size, no wait, readback,
 * profiling or write on the render thread. Never trust a pathname from Wine. */
static _Atomic uint64_t bcd_seen_shape[2];
static _Atomic uint32_t bcd_receipt_count[2];
static _Atomic uint64_t bcd_fx_generation;
__attribute__((visibility("hidden"))) void ideck_fx_prepare_receipts(void) {
  atomic_fetch_add_explicit(&bcd_fx_generation,1,memory_order_release);
  for (unsigned i=0;i<2;i++) {
    atomic_store_explicit(&bcd_seen_shape[i],0,memory_order_relaxed);
    atomic_store_explicit(&bcd_receipt_count[i],0,memory_order_relaxed);
  }
}
static void bcd_fx_completed(id<MTLCommandBuffer> command, unsigned stage,
                             NSUInteger w, NSUInteger h, NSUInteger dstW, NSUInteger dstH) {
  uint64_t shape = (uint64_t)w << 48 | (uint64_t)h << 32 | (uint64_t)dstW << 16 | (uint64_t)dstH;
  if (atomic_load_explicit(&bcd_seen_shape[stage],memory_order_relaxed)==shape ||
      atomic_load_explicit(&bcd_receipt_count[stage],memory_order_relaxed)>=6) return;
  if (atomic_exchange_explicit(&bcd_seen_shape[stage],shape,memory_order_relaxed)==shape) return;
  uint64_t generation=atomic_load_explicit(&bcd_fx_generation,memory_order_acquire);
  const char *profile=getenv("BCD_FX_RECEIPT");
  if (!profile || strlen(profile)!=16 || strspn(profile,"0123456789abcdef")!=16) return;
  const char *token=getenv("BCD_FX_LAUNCH");
  if (!token || strlen(token)!=16 || strspn(token,"0123456789abcdef")!=16) return;
  uint32_t serial=atomic_fetch_add_explicit(&bcd_receipt_count[stage],1,memory_order_relaxed)+1;
  if (serial>6) return;
  @autoreleasepool {
    NSString *name=[NSString stringWithFormat:@"BCD-MetalFX-%s-%u.txt",profile,stage];
    NSString *key=[NSString stringWithUTF8String:token];
    [command addCompletedHandler:^(id<MTLCommandBuffer> buffer) {
      if (generation!=atomic_load_explicit(&bcd_fx_generation,memory_order_acquire)) return;
      BOOL success=(buffer.status==MTLCommandBufferStatusCompleted);
      if (!success) atomic_store_explicit(&bcd_seen_shape[stage],0,memory_order_relaxed);
      dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY,0),^{
        @autoreleasepool {
          if (generation!=atomic_load_explicit(&bcd_fx_generation,memory_order_acquire)) return;
          if (serial<atomic_load_explicit(&bcd_receipt_count[stage],memory_order_relaxed)) return;
          NSURL *root=[[[NSFileManager defaultManager] URLsForDirectory:NSCachesDirectory inDomains:NSUserDomainMask] firstObject];
          if (!root) return;
          NSString *content=[NSString stringWithFormat:@"%@ %d %lu %lu %lu %lu",key,(int)success,
                (unsigned long)w,(unsigned long)h,(unsigned long)dstW,(unsigned long)dstH];
          if ([content writeToURL:[root URLByAppendingPathComponent:name] atomically:YES encoding:NSUTF8StringEncoding error:NULL])
            [[NSNotificationCenter defaultCenter] postNotificationName:@"BCDLocalFXCompleted" object:nil];
        }
      });
    }];
  }
}
