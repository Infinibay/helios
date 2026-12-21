// SPDX-License-Identifier: GPL-2.0 OR MIT
/*
 * helios_shm.c - Cacheable (Write-Back) PCI BAR2 mapper for QEMU ivshmem-plain
 *
 * Exposes QEMU ivshmem-plain (PCI 1af4:1110) BAR2 as /dev/helios-shm0 with
 * Write-Back (WB) PAT caching — matching Windows virtio-win ivshmem.sys
 * IVSHMEM_CACHE_CACHED — so host-backed KVM shared memory runs at full RAM
 * bandwidth (~20 GB/s) for both reads and writes on AMD and Intel guests
 * instead of uncached PCI sysfs resource2 (~240 MB/s).
 */

#include <linux/fs.h>
#include <linux/kernel.h>
#include <linux/miscdevice.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/pci.h>
#include <linux/version.h>

#define HELIOS_IVSHMEM_VENDOR_ID 0x1af4
#define HELIOS_IVSHMEM_DEVICE_ID 0x1110

struct helios_shm_dev {
	struct pci_dev *pdev;
	resource_size_t bar2_phys;
	resource_size_t bar2_len;
	struct miscdevice misc;
};

static struct helios_shm_dev *g_helios_dev;

static ssize_t size_show(struct device *dev, struct device_attribute *attr, char *buf)
{
	struct helios_shm_dev *hdev = g_helios_dev;

	if (!hdev)
		return -ENODEV;
	return sysfs_emit(buf, "%llu\n", (unsigned long long)hdev->bar2_len);
}
static DEVICE_ATTR_RO(size);

static struct attribute *helios_shm_attrs[] = {
	&dev_attr_size.attr,
	NULL,
};
ATTRIBUTE_GROUPS(helios_shm);

static loff_t helios_shm_llseek(struct file *filp, loff_t off, int whence)
{
	struct helios_shm_dev *hdev = g_helios_dev;

	if (!hdev)
		return -ENODEV;
	return fixed_size_llseek(filp, off, whence, hdev->bar2_len);
}

static int helios_shm_mmap(struct file *filp, struct vm_area_struct *vma)
{
	struct helios_shm_dev *hdev = g_helios_dev;
	unsigned long size;
	unsigned long off;
	unsigned long pfn;

	if (!hdev)
		return -ENODEV;

	if (!(vma->vm_flags & VM_SHARED))
		return -EINVAL;

	size = vma->vm_end - vma->vm_start;
	if (size == 0)
		return -EINVAL;

	if (vma->vm_pgoff > (ULONG_MAX >> PAGE_SHIFT))
		return -EINVAL;
	off = vma->vm_pgoff << PAGE_SHIFT;

	if (off >= hdev->bar2_len || size > hdev->bar2_len - off)
		return -EINVAL;

	/*
	 * Keep vma->vm_page_prot as default Write-Back (WB). Under KVM, QEMU
	 * ivshmem-plain BAR2 is backed by host RAM (WB in EPT/NPT) and is fully
	 * cache-coherent with host processes via hardware MESI/MOESI coherency.
	 */
#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 3, 0)
	vm_flags_set(vma, VM_DONTEXPAND | VM_DONTDUMP);
#else
	vma->vm_flags |= VM_DONTEXPAND | VM_DONTDUMP;
#endif

	pfn = (hdev->bar2_phys + off) >> PAGE_SHIFT;
	return remap_pfn_range(vma, vma->vm_start, pfn, size, vma->vm_page_prot);
}

static const struct file_operations helios_shm_fops = {
	.owner = THIS_MODULE,
	.llseek = helios_shm_llseek,
	.mmap = helios_shm_mmap,
};

static int helios_shm_probe(struct pci_dev *pdev, const struct pci_device_id *id)
{
	struct helios_shm_dev *hdev;
	resource_size_t start, len;
	int ret;

	if (g_helios_dev)
		return -EBUSY;

	ret = pci_enable_device(pdev);
	if (ret)
		return ret;

	start = pci_resource_start(pdev, 2);
	len = pci_resource_len(pdev, 2);
	if (!start || len < (4 * PAGE_SIZE)) {
		dev_err(&pdev->dev, "helios_shm: invalid BAR2 (start=%pa len=%pa)\n", &start, &len);
		pci_disable_device(pdev);
		return -ENODEV;
	}

	ret = pci_request_region(pdev, 2, "helios-shm");
	if (ret) {
		pci_disable_device(pdev);
		return ret;
	}

	hdev = devm_kzalloc(&pdev->dev, sizeof(*hdev), GFP_KERNEL);
	if (!hdev) {
		pci_release_region(pdev, 2);
		pci_disable_device(pdev);
		return -ENOMEM;
	}

	hdev->pdev = pdev;
	hdev->bar2_phys = start;
	hdev->bar2_len = len;
	hdev->misc.minor = MISC_DYNAMIC_MINOR;
	hdev->misc.name = "helios-shm0";
	hdev->misc.fops = &helios_shm_fops;
	hdev->misc.mode = 0660;
	hdev->misc.groups = helios_shm_groups;

	g_helios_dev = hdev;
	pci_set_drvdata(pdev, hdev);

	ret = misc_register(&hdev->misc);
	if (ret) {
		g_helios_dev = NULL;
		pci_release_region(pdev, 2);
		pci_disable_device(pdev);
		return ret;
	}

	dev_info(&pdev->dev, "helios_shm: /dev/helios-shm0 ready (BAR2 %pa, %llu MiB, Write-Back)\n",
		 &start, (unsigned long long)(len >> 20));
	return 0;
}

static void helios_shm_remove(struct pci_dev *pdev)
{
	struct helios_shm_dev *hdev = pci_get_drvdata(pdev);

	if (hdev) {
		misc_deregister(&hdev->misc);
		g_helios_dev = NULL;
	}
	pci_release_region(pdev, 2);
	pci_disable_device(pdev);
}

static const struct pci_device_id helios_shm_ids[] = {
	{ PCI_DEVICE(HELIOS_IVSHMEM_VENDOR_ID, HELIOS_IVSHMEM_DEVICE_ID) },
	{ 0, }
};
MODULE_DEVICE_TABLE(pci, helios_shm_ids);

static struct pci_driver helios_shm_driver = {
	.name = "helios_shm",
	.id_table = helios_shm_ids,
	.probe = helios_shm_probe,
	.remove = helios_shm_remove,
};

module_pci_driver(helios_shm_driver);

MODULE_LICENSE("Dual MIT/GPL");
MODULE_AUTHOR("Infinibay");
MODULE_DESCRIPTION("Infinibay Helios Write-Back PCI BAR2 mapper for QEMU ivshmem-plain");
MODULE_VERSION("0.1.0");
