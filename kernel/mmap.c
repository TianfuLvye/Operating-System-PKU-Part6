#include "include/types.h"
#include "include/riscv.h"
#include "include/memlayout.h"
#include "include/proc.h"
#include "include/vm.h"
#include "include/kalloc.h"
#include "include/string.h"
#include "include/printf.h"
#include "include/syscall.h"

#define NSWAP 64

static struct {
  struct spinlock lock;
  struct {
    int used;
    int pid;
    uint64 va;
    char data[PGSIZE];
  } slots[NSWAP];
} mmap_swap;

void
mmap_init(void)
{
  memset(&mmap_swap, 0, sizeof(mmap_swap));
  initlock(&mmap_swap.lock, "mmap_swap");
}

static int
alloc_global_swap_slot(int pid, uint64 va)
{
  acquire(&mmap_swap.lock);
  for (int i = 0; i < NSWAP; i++) {
    if (mmap_swap.slots[i].used == 0) {
      mmap_swap.slots[i].used = 1;
      mmap_swap.slots[i].pid = pid;
      mmap_swap.slots[i].va = va;
      release(&mmap_swap.lock);
      return i;
    }
  }
  release(&mmap_swap.lock);
  return -1;
}

// 调用时持有交换区锁。
static void
check_global_swap_slot(int slot, int pid, uint64 va)
{
  if (slot < 0 || slot >= NSWAP ||
      mmap_swap.slots[slot].used == 0 ||
      mmap_swap.slots[slot].pid != pid ||
      mmap_swap.slots[slot].va != va)
    panic("invalid mmap swap slot");
}

static void
free_global_swap_slot(int slot, int pid, uint64 va)
{
  acquire(&mmap_swap.lock);
  check_global_swap_slot(slot, pid, va);
  mmap_swap.slots[slot].used = 0;
  mmap_swap.slots[slot].pid = 0;
  mmap_swap.slots[slot].va = 0;
  release(&mmap_swap.lock);
}

static void
write_global_swap_slot(int slot, int pid, uint64 va, void *src)
{
  acquire(&mmap_swap.lock);
  check_global_swap_slot(slot, pid, va);
  memmove(mmap_swap.slots[slot].data, src, PGSIZE);
  release(&mmap_swap.lock);
}

static void
read_global_swap_slot(int slot, int pid, uint64 va, void *dst)
{
  acquire(&mmap_swap.lock);
  check_global_swap_slot(slot, pid, va);
  memmove(dst, mmap_swap.slots[slot].data, PGSIZE);
  release(&mmap_swap.lock);
}

static struct VMA *
find_mmap_vma(struct proc *p, uint64 va)
{
  for (struct VMA *v = p->head.vm_next; v != &p->head; v = v->vm_next)
    if (va >= v->vm_start && va < v->vm_end)
      return v;
  return 0;
}

static int
count_mmap_vmas(struct proc *p)
{
  int count = 0;
  for (struct VMA *v = p->head.vm_next; v != &p->head; v = v->vm_next)
    count++;
  return count;
}

static struct mmap_page *
find_mmap_page(struct VMA *v, uint64 va)
{
  for (struct mmap_page *page = v->pages; page; page = page->next)
    if (page->va == va)
      return page;
  return 0;
}

static struct mmap_page *
alloc_mmap_page(uint64 va)
{
  struct mmap_page *page = kalloc();
  if (page == 0)
    return 0;
  memset(page, 0, PGSIZE);
  page->va = va;
  page->swap_slot = -1;
  return page;
}

static int
mmap_permissions(struct VMA *v)
{
  int perm = PTE_U;
  if (v->prot & PROT_READ)
    perm |= PTE_R;
  if (v->prot & PROT_WRITE)
    perm |= PTE_W;
  if (v->prot & PROT_EXEC)
    perm |= PTE_X;
  return perm;
}

static int
map_mmap_page(struct proc *p, struct VMA *v, uint64 va, void *mem)
{
  pte_t *upte = walk(p->pagetable, va, 1);
  if (upte == 0)
    return -1;
  pte_t *kpte = walk(p->kpagetable, va, 1);
  if (kpte == 0)
    return -1;
  if ((*upte & PTE_V) || (*kpte & PTE_V))
    panic("mmap remap");

  int perm = mmap_permissions(v);
  *upte = PA2PTE((uint64)mem) | perm | PTE_V;
  *kpte = PA2PTE((uint64)mem) | (perm & ~PTE_U) | PTE_V;
  sfence_vma();
  return 0;
}

static uint64
resident_mmap_pa(struct proc *p, uint64 va)
{
  pte_t *upte = walk(p->pagetable, va, 0);
  pte_t *kpte = walk(p->kpagetable, va, 0);
  if (upte == 0 || kpte == 0 ||
      (*upte & PTE_V) == 0 || (*kpte & PTE_V) == 0 ||
      (*upte & PTE_U) == 0 || (*kpte & PTE_U) != 0 ||
      (*upte & (PTE_R | PTE_W | PTE_X)) == 0 ||
      (*kpte & (PTE_R | PTE_W | PTE_X)) == 0 ||
      PTE2PA(*upte) != PTE2PA(*kpte))
    panic("invalid resident mmap page");
  return PTE2PA(*upte);
}

static void
unmap_mmap_page(struct proc *p, uint64 va)
{
  uint64 pa = resident_mmap_pa(p, va);
  vmunmap(p->kpagetable, va, 1, 0);
  vmunmap(p->pagetable, va, 1, 0);
  sfence_vma();
  kfree((void *)pa);
}

static struct mmap_page *
select_victim_page(struct proc *p)
{
  struct mmap_page *victim = 0;
  for (struct VMA *v = p->head.vm_next; v != &p->head; v = v->vm_next) {
    for (struct mmap_page *page = v->pages; page; page = page->next) {
      if (page->state != MMAP_RESIDENT)
        continue;
#if defined(ALGO_FIFO)
      if (victim == 0 || page->load_seq < victim->load_seq)
        victim = page;
#elif defined(ALGO_LRU)
      if (victim == 0 || page->access_seq < victim->access_seq)
        victim = page;
#else
#error "Select ALGO_FIFO or ALGO_LRU"
#endif
    }
  }
  return victim;
}

static int
swap_out(struct proc *p, struct mmap_page *page)
{
  if (page == 0 || page->state != MMAP_RESIDENT)
    panic("invalid mmap victim");
  int slot = alloc_global_swap_slot(p->pid, page->va);
  if (slot < 0)
    return -1;
  uint64 pa = resident_mmap_pa(p, page->va);
  write_global_swap_slot(slot, p->pid, page->va, (void *)pa);
  unmap_mmap_page(p, page->va);
  page->state = MMAP_SWAPPED;
  page->swap_slot = slot;
  p->mmap_resident_pages--;
  p->page_swap_count++;
  return 0;
}

int
mmap_handle_fault(struct proc *p, uint64 addr, uint64 cause)
{
  uint64 va = PGROUNDDOWN(addr);
  struct VMA *v = find_mmap_vma(p, va);
  if (v == 0)
    return -1;
  if (cause == 13) {
    if ((v->prot & PROT_READ) == 0)
      return -1;
  } else if (cause == 15) {
    if ((v->prot & PROT_WRITE) == 0)
      return -1;
  } else if (cause == 12) {
    if ((v->prot & PROT_EXEC) == 0)
      return -1;
  } else {
    return -1;
  }

  struct mmap_page *page = find_mmap_page(v, va);
  int fresh = page == 0;
  if (!fresh && page->state == MMAP_RESIDENT)
    return -1;
  if (fresh) {
    page = alloc_mmap_page(va);
    if (page == 0)
      return -1;
  }

  if (p->max_page_in_mem > 0 &&
      p->mmap_resident_pages >= p->max_page_in_mem) {
    struct mmap_page *victim = select_victim_page(p);
    if (victim == 0)
      panic("mmap resident count");
    if (swap_out(p, victim) < 0)
      goto fail;
  }

  char *mem = kalloc();
  if (mem == 0)
    goto fail;
  if (fresh)
    memset(mem, 0, PGSIZE);
  else
    read_global_swap_slot(page->swap_slot, p->pid, va, mem);

  if (map_mmap_page(p, v, va, mem) < 0) {
    kfree(mem);
    goto fail;
  }
  if (!fresh)
    free_global_swap_slot(page->swap_slot, p->pid, va);
  page->state = MMAP_RESIDENT;
  page->swap_slot = -1;
  page->load_seq = ++p->mmap_seq;
  page->access_seq = page->load_seq;
  if (fresh) {
    page->next = v->pages;
    v->pages = page;
  }
  p->mmap_resident_pages++;
  return 0;

fail:
  if (fresh)
    kfree(page);
  return -1;
}

int
mmap_set_limit(struct proc *p, int limit)
{
  if (limit <= 0)
    return -1;
  while (p->mmap_resident_pages > limit) {
    struct mmap_page *victim = select_victim_page(p);
    if (victim == 0)
      panic("mmap resident count");
    if (swap_out(p, victim) < 0)
      return -1;
  }
  p->max_page_in_mem = limit;
  return 0;
}

int
mmap_access_notify(struct proc *p, uint64 addr)
{
  uint64 va = PGROUNDDOWN(addr);
  struct VMA *v = find_mmap_vma(p, va);
  if (v == 0)
    return -1;
  struct mmap_page *page = find_mmap_page(v, va);
  if (page == 0 || page->state != MMAP_RESIDENT)
    return -1;
  page->access_seq = ++p->mmap_seq;
  return 0;
}

void
mmap_release_range(struct proc *p, struct VMA *v, uint64 start, uint64 end)
{
  struct mmap_page **link = &v->pages;
  while (*link) {
    struct mmap_page *page = *link;
    if (page->va < start || page->va >= end) {
      link = &page->next;
      continue;
    }
    if (page->state == MMAP_RESIDENT) {
      unmap_mmap_page(p, page->va);
      p->mmap_resident_pages--;
    } else if (page->state == MMAP_SWAPPED) {
      free_global_swap_slot(page->swap_slot, p->pid, page->va);
    } else {
      panic("invalid mmap page state");
    }
    *link = page->next;
    kfree(page);
  }
}

void
mmap_release_all(struct proc *p)
{
  while (p->head.vm_next != &p->head) {
    struct VMA *v = p->head.vm_next;
    mmap_release_range(p, v, v->vm_start, v->vm_end);
    v->vm_prev->vm_next = v->vm_next;
    v->vm_next->vm_prev = v->vm_prev;
    freeshare(v);
  }
  if (p->mmap_resident_pages != 0)
    panic("mmap release count");
}

int
mmap_clone(struct proc *old, struct proc *child)
{
  child->max_page_in_mem = old->max_page_in_mem;
  child->mmap_seq = old->mmap_seq;
  child->page_swap_count = 0;

  for (struct VMA *v = old->head.vm_next; v != &old->head; v = v->vm_next) {
    struct VMA *copy = allocshare();
    if (copy == 0)
      goto fail;
    copy->vm_start = v->vm_start;
    copy->vm_end = v->vm_end;
    copy->prot = v->prot;
    copy->flags = v->flags;
    copy->vm_off = v->vm_off;
    copy->pages = 0;
    copy->vm_prev = child->head.vm_prev;
    copy->vm_next = &child->head;
    child->head.vm_prev->vm_next = copy;
    child->head.vm_prev = copy;

    for (struct mmap_page *page = v->pages; page; page = page->next) {
      struct mmap_page *np = alloc_mmap_page(page->va);
      if (np == 0)
        goto fail;
      np->state = page->state;
      np->load_seq = page->load_seq;
      np->access_seq = page->access_seq;

      if (page->state == MMAP_RESIDENT) {
        char *mem = kalloc();
        if (mem == 0) {
          kfree(np);
          goto fail;
        }
        memmove(mem, (void *)resident_mmap_pa(old, page->va), PGSIZE);
        if (map_mmap_page(child, copy, page->va, mem) < 0) {
          kfree(mem);
          kfree(np);
          goto fail;
        }
        child->mmap_resident_pages++;
      } else if (page->state == MMAP_SWAPPED) {
        int slot = alloc_global_swap_slot(child->pid, page->va);
        if (slot < 0) {
          kfree(np);
          goto fail;
        }
        acquire(&mmap_swap.lock);
        check_global_swap_slot(page->swap_slot, old->pid, page->va);
        check_global_swap_slot(slot, child->pid, page->va);
        memmove(mmap_swap.slots[slot].data,
                mmap_swap.slots[page->swap_slot].data, PGSIZE);
        release(&mmap_swap.lock);
        np->swap_slot = slot;
      } else {
        panic("invalid mmap clone state");
      }
      np->next = copy->pages;
      copy->pages = np;
    }
  }
  return 0;

fail:
  mmap_release_all(child);
  return -1;
}

uint64
mymmap(int fd, uint64 addr, uint64 len, int prot, int flags, uint64 offset)
{
  struct proc *p = myproc();
  if (addr != 0 || fd != -1 || offset != 0 || len == 0 ||
      flags != (MAP_PRIVATE | MAP_ANONYMOUS) ||
      (prot & ~(PROT_READ | PROT_WRITE | PROT_EXEC)) != 0 ||
      ((prot & PROT_WRITE) && (prot & PROT_READ) == 0))
    return (uint64)-1;
  if (len > MAXUVA || p->sz >= MAXUVA || count_mmap_vmas(p) >= MAX_VMA)
    return (uint64)-1;

  len = PGROUNDUP(len);
  uint64 lower = PGROUNDUP(p->sz);
  uint64 upper = MAXUVA;
  struct VMA *v;
  for (v = p->head.vm_next; v != &p->head; v = v->vm_next) {
    if (upper >= v->vm_end && len <= upper - v->vm_end)
      break;
    upper = v->vm_start;
  }
  if (v == &p->head && (upper < lower || len > upper - lower))
    return (uint64)-1;
  addr = upper - len;

  struct VMA *mapped = allocshare();
  if (mapped == 0)
    return (uint64)-1;
  mapped->vm_start = addr;
  mapped->vm_end = upper;
  mapped->prot = prot;
  mapped->flags = flags;
  mapped->vm_off = offset;
  mapped->pages = 0;
  mapped->vm_prev = v->vm_prev;
  mapped->vm_next = v;
  v->vm_prev->vm_next = mapped;
  v->vm_prev = mapped;
  return addr;
}

uint64
sys_mmap(void)
{
  uint64 addr;
  int len, prot, flags, fd, offset;
  if (argaddr(0, &addr) < 0 || argint(1, &len) < 0 ||
      argint(2, &prot) < 0 || argint(3, &flags) < 0 ||
      argint(4, &fd) < 0 || argint(5, &offset) < 0 || len <= 0 || offset < 0)
    return (uint64)-1;
  return mymmap(fd, addr, (uint64)len, prot, flags, (uint64)offset);
}

uint64
sys_munmap(void)
{
  uint64 addr;
  int len;
  if (argaddr(0, &addr) < 0 || argint(1, &len) < 0 ||
      len <= 0 || addr % PGSIZE != 0)
    return (uint64)-1;

  struct proc *p = myproc();
  struct VMA *v = find_mmap_vma(p, addr);
  uint64 size = PGROUNDUP((uint64)len);
  if (v == 0 || size > v->vm_end - addr)
    return (uint64)-1;
  uint64 end = addr + size;
  uint64 old_start = v->vm_start;
  uint64 old_end = v->vm_end;
  struct VMA *right = 0;

  if (addr > old_start && end < old_end) {
    if (count_mmap_vmas(p) >= MAX_VMA)
      return (uint64)-1;
    right = allocshare();
    if (right == 0)
      return (uint64)-1;
    right->vm_start = end;
    right->vm_end = old_end;
    right->prot = v->prot;
    right->flags = v->flags;
    right->vm_off = v->vm_off + end - old_start;
    right->pages = 0;
  }

  mmap_release_range(p, v, addr, end);
  if (addr == old_start && end == old_end) {
    v->vm_prev->vm_next = v->vm_next;
    v->vm_next->vm_prev = v->vm_prev;
    freeshare(v);
  } else if (addr == old_start) {
    v->vm_start = end;
    v->vm_off += size;
  } else if (end == old_end) {
    v->vm_end = addr;
  } else {
    struct mmap_page **link = &v->pages;
    while (*link) {
      struct mmap_page *page = *link;
      if (page->va >= end) {
        *link = page->next;
        page->next = right->pages;
        right->pages = page;
      } else {
        link = &page->next;
      }
    }
    v->vm_end = addr;
    right->vm_prev = v->vm_prev;
    right->vm_next = v;
    v->vm_prev->vm_next = right;
    v->vm_prev = right;
  }
  return 0;
}
