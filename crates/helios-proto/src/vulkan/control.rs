//! Control, authentication, and single-use HMAC-SHA256 `jti` ticket payloads.

use super::capabilities::PhysicalDeviceSnapshot;
use crate::codec::{BinReader, BinWriter, ProtoError};
use hmac::{Hmac, Mac};
use sha2::Sha256;

type HmacSha256 = Hmac<Sha256>;

// ---------------------------------------------------------------------------
// 1. Control, Auth & Single-Use HMAC-SHA256 `jti` Tickets (Spec 05 §3.2)
// ---------------------------------------------------------------------------

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClientKind {
    GpuGuest = 1,
    Viewer = 2,
}

impl TryFrom<u8> for ClientKind {
    type Error = ProtoError;
    fn try_from(raw: u8) -> Result<Self, Self::Error> {
        match raw {
            1 => Ok(Self::GpuGuest),
            2 => Ok(Self::Viewer),
            _ => Err(ProtoError::InvalidEnumValue {
                field: "ClientKind",
                value: raw as u64,
            }),
        }
    }
}

/// Computes lowercase hex HMAC-SHA256 for `(vm_id, jti, expires_unix_s)`.
pub fn sign_auth_ticket(secret: &[u8], vm_id: &str, jti: &str, expires_unix_s: u64) -> String {
    let mut mac = HmacSha256::new_from_slice(secret).expect("HMAC accepts any key length");
    mac.update(vm_id.as_bytes());
    mac.update(b"|");
    mac.update(jti.as_bytes());
    mac.update(b"|");
    mac.update(&expires_unix_s.to_le_bytes());
    hex::encode(mac.finalize().into_bytes())
}

/// Constant-time HMAC-SHA256 verification for `(vm_id, jti, expires_unix_s, ticket_hex)`.
pub fn verify_auth_ticket(
    secret: &[u8],
    vm_id: &str,
    jti: &str,
    expires_unix_s: u64,
    ticket_hex: &str,
) -> bool {
    let Ok(provided) = hex::decode(ticket_hex) else {
        return false;
    };
    let mut mac = HmacSha256::new_from_slice(secret).expect("HMAC accepts any key length");
    mac.update(vm_id.as_bytes());
    mac.update(b"|");
    mac.update(jti.as_bytes());
    mac.update(b"|");
    mac.update(&expires_unix_s.to_le_bytes());
    mac.verify_slice(&provided).is_ok()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuthHelloReq {
    pub client_kind: ClientKind,
    pub protocol_version: u32,
    pub vm_id: String,
    pub jti: String,
    pub expires_unix_s: u64,
    pub ticket_hmac_hex: String,
    pub requested_features: u64,
}

impl AuthHelloReq {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_u8(self.client_kind as u8);
        w.write_u32(self.protocol_version);
        w.write_str(&self.vm_id)?;
        w.write_str(&self.jti)?;
        w.write_u64(self.expires_unix_s);
        w.write_str(&self.ticket_hmac_hex)?;
        w.write_u64(self.requested_features);
        Ok(())
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            client_kind: ClientKind::try_from(r.read_u8()?)?,
            protocol_version: r.read_u32()?,
            vm_id: r.read_str_capped(256)?.to_owned(),
            jti: r.read_str_capped(128)?.to_owned(),
            expires_unix_s: r.read_u64()?,
            ticket_hmac_hex: r.read_str_capped(128)?.to_owned(),
            requested_features: r.read_u64()?,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuthAckResp {
    pub accepted: bool,
    pub active_features: u64,
    pub error_code: u32,
    pub message: String,
}

impl AuthAckResp {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_bool(self.accepted);
        w.write_u64(self.active_features);
        w.write_u32(self.error_code);
        w.write_str(&self.message)
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            accepted: r.read_bool()?,
            active_features: r.read_u64()?,
            error_code: r.read_u32()?,
            message: r.read_str_capped(1024)?.to_owned(),
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CreateContextReq {
    pub app_name: String,
    pub api_version: u32,
}

impl CreateContextReq {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_str(&self.app_name)?;
        w.write_u32(self.api_version);
        Ok(())
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            app_name: r.read_str_capped(256)?.to_owned(),
            api_version: r.read_u32()?,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CreateContextResp {
    pub context_id: u64,
    pub snapshot: PhysicalDeviceSnapshot,
}

impl CreateContextResp {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_u64(self.context_id);
        self.snapshot.encode(w)
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        let context_id = r.read_u64()?;
        let snapshot = PhysicalDeviceSnapshot::decode(r)?;
        Ok(Self {
            context_id,
            snapshot,
        })
    }
}
