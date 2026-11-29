#pragma once
#include <stdint.h>

struct device_hash_info {
    uint8_t guid[16];
    int32_t pci_domain, pci_bus, pci_device;
};

void integrity_single_pass(uint8_t a[66], uint8_t b);
void integrity_pass2(uint8_t r[66]);
void integrity_check(uint32_t version, uint64_t unix_seconds, uint32_t driver_version, uint32_t process,
                     uint32_t thread, const void *integrity_table, const void *cudart_table,
                     const void *fn_address, uint32_t devices, const struct device_hash_info *dev,
                     uint64_t out[2]);
